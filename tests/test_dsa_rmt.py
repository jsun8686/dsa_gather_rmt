# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
"""dsa_rmt 唯一测试：dsa_scatter_rmt（导出）→ dsa_gather_rmt（回源）round-trip
对拍 + eager/graph 双模式性能 + 多核（block_dim）矩阵。

流程（单 (blockDim, mode) 点，每 bd 独立进程）：
    build_case（staging + resident 块池 + 索引元数据）
    → RmtPool.create（握手建链，逐核通道）
    → 块表导出（scatter：拷贝清单整块写入远端单区，恒等/perm 布局）
    → gather submit → synchronize → result
    → golden round-trip 对拍（written 集合数据 + sentinel untouched 精确一致）
    → Event 计时（warmup×3 + repeat 中位）→ csv 行

用法：python -m tests.test_dsa_rmt --server <ip:port> --device 1
    [--bs 4 --query-count 256 --key-len 4096 --misses-per-req 64]
    [--block-dim 1] [--mode eager|graph|both] [--repeat 10] [--perm]
    [--kv-dim 512 --rope-dim 64]

多核矩阵（外层循环，每 bd 独立进程规避进程内多池的设备状态残留）：
    for bd in 1 2 4 8; do python -m tests.test_dsa_rmt --server ... --block-dim $bd; done
"""

import argparse
import os
import sys
import time

import torch
import torch_npu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dsa_rmt import (RmtPool, load_dsa_rmt_ops,  # noqa: E402
                     npu_dsa_gather_rmt_submit, npu_dsa_gather_rmt_result,
                     npu_dsa_scatter_rmt_submit, npu_dsa_scatter_rmt_result)

FATBIN_CANDIDATES = [
    "/usr/local/fatbin/dsa_rmt_kernel/dsa_rmt_kernel.o",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build/kernel/dsa_rmt_kernel.o"),
]

BLOCK_SIZE = 128
KV_DIM, ROPE_DIM = 512, 64
REC_DIM = KV_DIM + ROPE_DIM  # 单记录 = kv‖rope 拼接（记录内分段偏移见 golden 公式）
SENTINEL = -1000.0
# 每 miss 记录搬运字节 = 单 token 记录（kv‖rope 拼接，fp16）；gather per-token、scatter per-block
REC_BYTES = REC_DIM * 2


def fill_staging(flat):
    """按 golden 公式填充：value = (token % 512) + col + (col≥KV_DIM ? 1024 : 0)（值自识别）。
    整型求和后单次转 fp16：fp16 整数仅 ≤2048 精确，>2048 时两侧舍入路径必须一致。"""
    tok = torch.arange(flat.shape[0], dtype=torch.int32, device=flat.device).remainder(512)
    col = torch.arange(flat.shape[1], dtype=torch.int32, device=flat.device)
    seg = torch.where(col < KV_DIM, 0, 1024)
    flat.copy_((tok.view(-1, 1) + (col + seg).view(1, -1)).to(flat.dtype))


def golden_check(host_kv, res_kv, pool_idx, topk, slots, mask, ctx):
    """round-trip 对拍：written 集合数据 + sentinel untouched 精确一致（CPU 标准答案）。"""
    bs = ctx["bs"]
    active = mask.cpu().to(torch.bool)
    batch_rows = torch.arange(bs, dtype=torch.int64).view(-1, 1).expand_as(active)
    source_slots = (pool_idx.cpu().view(-1, 1).to(torch.int64) * ctx["host_slots_per_entry"] +
                    topk.cpu().to(torch.int64))[active]
    dest_flat = (batch_rows * ctx["res_slots_per_req"] + slots.cpu().to(torch.int64))[active]
    expected_sources = torch.full((ctx["res_blk_num"] * BLOCK_SIZE,), -1, dtype=torch.int64)
    expected_sources[dest_flat] = source_slots
    written = expected_sources.ge(0).nonzero(as_tuple=False).flatten()
    src = expected_sources.index_select(0, written)

    col = torch.arange(REC_DIM, dtype=torch.int32)
    seg = torch.where(col < KV_DIM, 0, 1024)  # rope 段偏移（记录内分段）
    rec_exp = (src.remainder(512).view(-1, 1) + (col + seg).view(1, -1)).to(torch.float16)
    rec_flat = res_kv.view(-1, REC_DIM)
    dev_idx = written.to(res_kv.device)
    assert torch.equal(rec_flat.index_select(0, dev_idx).cpu(), rec_exp), "records mismatch"
    touched = rec_flat.ne(SENTINEL).any(dim=1)
    assert torch.equal(touched.cpu(), expected_sources.ge(0)), "untouched destinations mismatch (zero-copy broken)"
    return int(written.numel())


def build_case(bs, query_count, key_len, misses_per_req, perm, dev):
    """按参数构造张量组与索引元数据（推导量与 golden 语义对齐）。"""
    host_blk_per_req = key_len // BLOCK_SIZE
    host_blk_num = bs * host_blk_per_req
    total_slots = query_count  # resident slot 容量 = 每请求 query 槽位（恒等分配）
    res_blk_per_req = (total_slots + BLOCK_SIZE - 1) // BLOCK_SIZE
    res_blk_num = bs * res_blk_per_req
    ctx = dict(bs=bs, host_slots_per_entry=host_blk_per_req * BLOCK_SIZE,
               res_slots_per_req=res_blk_per_req * BLOCK_SIZE, res_blk_num=res_blk_num,
               host_blk_num=host_blk_num)

    hbm_elems = (host_blk_num + res_blk_num) * BLOCK_SIZE * REC_DIM
    hbm = torch.empty(hbm_elems, dtype=torch.float16, device=dev)
    h_num = host_blk_num * BLOCK_SIZE
    host_kv = hbm[:h_num * REC_DIM].view(host_blk_num, BLOCK_SIZE, REC_DIM)
    res_kv = hbm[h_num * REC_DIM:].view(res_blk_num, BLOCK_SIZE, REC_DIM)
    fill_staging(host_kv.view(-1, REC_DIM))
    res_kv.fill_(SENTINEL)

    host_tbl = torch.arange(host_blk_num, dtype=torch.int32, device=dev).view(bs, host_blk_per_req)
    res_tbl = torch.arange(res_blk_num, dtype=torch.int32, device=dev).view(bs, res_blk_per_req)
    pool_idx = torch.roll(torch.arange(bs, dtype=torch.int32), shifts=1).to(dev)  # 两跳寻址验证
    step = max(1, key_len // query_count)
    topk = (torch.arange(query_count, dtype=torch.int32) * step).remainder(key_len).view(1, -1).repeat(bs, 1).to(dev)
    slots = torch.arange(query_count, dtype=torch.int32).view(1, -1).repeat(bs, 1).to(dev)
    miss_pos = torch.arange(misses_per_req, dtype=torch.int64) * query_count // max(misses_per_req, 1)
    mask_row = torch.zeros(query_count, dtype=torch.int32)
    mask_row[miss_pos] = 1
    mask = mask_row.view(1, -1).repeat(bs, 1).to(dev)

    records = int(mask.sum().item())
    return dict(hbm=hbm, host_kv=host_kv, res_kv=res_kv,
                host_tbl=host_tbl, res_tbl=res_tbl, pool_idx=pool_idx, topk=topk, slots=slots, mask=mask,
                ctx=ctx, records=records,
                perm=torch.randperm(host_blk_num) if perm else None)


def build_layout(case, dev):
    """远端段块布局 + scatter/gather 表组（恒等或 perm 布局）。

    远端段单区：[f_blk 个块]（每块 BLOCK_SIZE 条 kv 记录，rope 融入）；
    scatter 拷贝清单 块 q → 目标块 slot[q]（恒等 slot=q；perm slot=perm[q]）；
    gather 每源物理块的远端基址与其目标块的自然位置一致（round-trip 对拍
    公式与 golden 同源）。
    """
    host_kv = case["host_kv"]
    f_blk = host_kv.shape[0]
    seg_base = case["seg_base"]
    blk_bytes = BLOCK_SIZE * REC_BYTES

    perm = case["perm"]
    if perm is None:
        gslot = torch.arange(f_blk, dtype=torch.int64)
    else:
        gslot = perm.detach().to("cpu", torch.int64)
    route = (gslot // f_blk).to(dev)  # 单段布局恒 0（保留表语义）
    slot = (gslot % f_blk).to(dev)

    # gather 表：每源物理块 q 的远端基址（= 其目标块 slot[q] 的自然位置）
    kv_addr = (seg_base + slot * blk_bytes).to(torch.int64)

    # scatter 表：目标块自然位置（恒等放置）+ 拷贝清单
    ar = torch.arange(f_blk, dtype=torch.int64)
    sc_kv_addr = (seg_base + ar * blk_bytes).to(dev)
    sc_route = torch.zeros(f_blk, dtype=torch.int64, device=dev)
    src_blk = torch.arange(f_blk, dtype=torch.int32, device=dev)
    dst_blk = slot.to(torch.int32)
    return dict(route=route, kv_addr=kv_addr, sc_kv_addr=sc_kv_addr, sc_route=sc_route,
                src_blk=src_blk, dst_blk=dst_blk, blocks=f_blk)


def median_us(launch, repeat):
    """Event 计时中位数（μs）：量 stream 上内核数据面时间（submit→record）。"""
    for _ in range(3):  # warmup（fatbin lazy load 已由外层 eager 首跑覆盖）
        launch()
    torch.npu.synchronize()
    ts = []
    for _ in range(repeat):
        s = torch.npu.Event(enable_timing=True)
        e = torch.npu.Event(enable_timing=True)
        s.record()
        launch()
        e.record()
        torch.npu.synchronize()
        ts.append(s.elapsed_time(e) * 1000.0)  # ms → us
    ts.sort()
    return ts[len(ts) // 2]


def run_point(bd, case, server_ip, server_port, device, fatbin, mode, repeat, channels_per_core):
    """单 (bd, mode) 点：建池 → 导出 → gather 对拍 → 性能。"""
    pool = RmtPool(server_ip, server_port, device, n_cores=bd, channels_per_core=channels_per_core)
    try:
        pool.create(case["hbm"].data_ptr(), case["hbm"].numel() * 2, fatbin)
        case["seg_base"] = pool.seg_base
        layout = build_layout(case, torch.device("npu", device))

        # 导出（scatter：块表一次写，源池即 host_kv 原生块池）
        host_kv4 = case["host_kv"].view(-1, BLOCK_SIZE, 1, REC_DIM)
        t0 = time.time()
        hs = npu_dsa_scatter_rmt_submit(host_kv4, layout["src_blk"], layout["dst_blk"],
                                        pool.mc_table, layout["sc_route"], layout["sc_kv_addr"])
        torch.npu.synchronize()
        npu_dsa_scatter_rmt_result(hs)
        print("[test] scatter done, blocks=%d (%.2fs)" % (layout["blocks"], time.time() - t0))

        kv4 = case["res_kv"].view(case["res_kv"].shape[0], BLOCK_SIZE, 1, REC_DIM)
        bs = case["mask"].shape[0]

        def submit():
            return npu_dsa_gather_rmt_submit(
                kv4, case["res_tbl"], case["host_tbl"], case["pool_idx"], case["topk"],
                case["slots"], case["mask"], BLOCK_SIZE, bs, pool.mc_table, layout["route"],
                layout["kv_addr"], n_channels=pool.channels_per_core)

        # eager warmup 首跑（fatbin lazy load 图外纪律）+ round-trip 对拍
        h = submit()
        try:
            torch.npu.synchronize()
            npu_dsa_gather_rmt_result(h)
        except RuntimeError:
            # 崩溃取证：状态页飞行记录仪（w0 终态/w1 作数；w2=make 时刻 context 指针、
            # w3=失败时刻指针、w4=句柄 rank/size、w5=上下文深度域、w6=预留态/item_bb、
            # w7=缓存尾）
            from dsa_rmt.ops import _dsa_rmt
            for i in range(bd):
                ws = [_dsa_rmt.peek_status(h.status_addr + i * 64 + j * 8) for j in range(8)]
                print("[peek] core%d %s" % (i, " ".join("w%d=0x%016x" % (j, w) for j, w in enumerate(ws))))
            raise
        n = golden_check(case["host_kv"], case["res_kv"],
                         case["pool_idx"], case["topk"], case["slots"], case["mask"], case["ctx"])
        print("[test] golden PASS (bd=%d records=%d perm=%s)" % (
            bd, n, "on" if case["perm"] is not None else "off"))

        results = {}
        if mode in ("eager", "both"):
            results["eager"] = median_us(submit, repeat)
        if mode in ("graph", "both"):
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, auto_dispatch_capture=True):
                submit()
            results["graph"] = median_us(lambda: graph.replay(), repeat)
        return results
    finally:
        pool.destroy()


def main():
    global KV_DIM, ROPE_DIM, REC_DIM, REC_BYTES  # 声明须先于 argparse 默认值对常量的读取
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=str, required=True, help="pool server ip:port")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--bs", type=int, default=4, help="num_requests")
    ap.add_argument("--query-count", type=int, default=256, help="每请求 top-K query 槽位数")
    ap.add_argument("--key-len", type=int, default=4096, help="每池行 KV 序列长度（token 数）")
    ap.add_argument("--misses-per-req", type=int, default=64, help="每请求 miss 记录数（均匀散布）")
    ap.add_argument("--perm", action="store_true", help="远端块布局随机洗牌（打散 placement）")
    ap.add_argument("--block-dim", type=int, default=1, help="每进程单值（多 bd 用外层循环独立进程）")
    ap.add_argument("--channels-per-core", type=int, default=1, help="每核通道数（多段路由，1..8）")
    ap.add_argument("--mode", type=str, default="both", choices=["eager", "graph", "both"])
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--kv-dim", type=int, default=KV_DIM, help="记录 kv 段元素数（golden 分段偏移基准）")
    ap.add_argument("--rope-dim", type=int, default=ROPE_DIM, help="记录 rope 段元素数")
    args = ap.parse_args()
    assert args.query_count > 0 and args.key_len % BLOCK_SIZE == 0 and \
        0 < args.misses_per_req <= args.query_count, \
        "query_count>0, key_len must be multiple of BLOCK_SIZE(128), 0<misses_per_req<=query_count"
    KV_DIM, ROPE_DIM = args.kv_dim, args.rope_dim
    REC_DIM = KV_DIM + ROPE_DIM
    REC_BYTES = REC_DIM * 2
    assert KV_DIM > 0 and ROPE_DIM > 0 and REC_BYTES % 32 == 0, \
        "kv-dim/rope-dim must be positive and record bytes 32B aligned"

    torch.manual_seed(42)
    dev = torch.device("npu", args.device)
    torch.npu.set_device(dev)
    fatbin = next((p for p in FATBIN_CANDIDATES if os.path.exists(p)), None)
    assert fatbin, "fatbin not found: %s" % FATBIN_CANDIDATES
    load_dsa_rmt_ops()
    server_ip, server_port = args.server.rsplit(":", 1)

    case = build_case(args.bs, args.query_count, args.key_len, args.misses_per_req, args.perm, dev)
    bd = args.block_dim
    assert bd >= 1, "block-dim must be >= 1"
    moved = case["records"] * REC_BYTES
    print("[test] bs=%d query_count=%d key_len=%d misses_per_req=%d → records=%d rec_bytes=%d moved=%.1f MB" % (
        args.bs, args.query_count, args.key_len, args.misses_per_req,
        case["records"], REC_BYTES, moved / 1e6))
    print("[test] point: block_dim=%d mode=%s repeat=%d perm=%s ch/core=%d" % (
        bd, args.mode, args.repeat, "on" if case["perm"] is not None else "off", args.channels_per_core))

    res = run_point(bd, case, server_ip, int(server_port), args.device, fatbin, args.mode,
                    args.repeat, args.channels_per_core)
    for m, us in res.items():
        bw = moved / (us / 1e6) / 1e9
        print("[perf] bd=%d,%s,%d,%.1f,%.2f,%d,%.1f" % (bd, m, args.repeat, us, bw, case["records"], moved / 1e6))
    print("\n[test] done.（csv 列：bd,mode,repeat,median_us,BW_GBps,records,moved_MB）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
