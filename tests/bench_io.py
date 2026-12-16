# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
"""dsa_gather_rmt IO 矩阵基准：mem-kind（host/hbm）× block-dim（1/2/4/8）×
io size（1K/2K/4K/8K，单记录字节）→ IOPS / 带宽统计。

口径：
    - io size = 单记录搬运字节（kv‖rope 拼接各半，fp16；每记录 1 条 WQE）；
    - IOPS = 记录数 / 中位耗时，BW = 搬运字节 / 中位耗时（GB/s 十进制）；
    - 每 launch 总搬运量恒定（--total-mb，默认 128MB）：io 越大记录数越少，
      远端段占用量与总搬运量恒等（全量读一遍）；
    - 每个 (bd, io) 点在独立子进程跑 tests.test_dsa_rmt（规避进程内多池的
      设备状态残留），解析其 [perf] csv 行聚合出表。

server 由使用者按轮次启动（代码无需变更）：双介质默认顺序 host→hbm，轮间
停下等待重启确认；单介质用 --kinds host 免交互。

用法：
    python -m tests.bench_io --server 127.0.0.1:27000 --device 1
    # 轮 1 前启动：dsa_pool_server --device 2 ... --mem-kind host
    # 脚本提示后重启：dsa_pool_server --device 2 ... --mem-kind hbm
"""

import argparse
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BS = 16  # 每点固定请求数


def io_label(io):
    return "%dKB" % (io // 1024) if io % 1024 == 0 else "%dB" % io


def run_point(kind, io, bd, server, device, mode, repeat, total_bytes, eid_layer):
    """单点子进程：成功返回 [{kind,io,bd,mode,median_us,bw,records,moved_mb}, ...]。"""
    kv_dim = rope_dim = io // 4
    qc = max(128, total_bytes // (io * BS) // 128 * 128)
    cmd = [sys.executable, "-u", "-m", "tests.test_dsa_rmt", "--server", server,
           "--device", str(device), "--bs", str(BS), "--query-count", str(qc),
           "--key-len", str(qc), "--misses-per-req", str(qc),
           "--kv-dim", str(kv_dim), "--rope-dim", str(rope_dim),
           "--block-dim", str(bd), "--mode", mode, "--repeat", str(repeat),
           "--eid-layer", str(eid_layer)]
    print("[bench] run: mem=%s io=%s bd=%d qc=%d kv_dim=%d rope_dim=%d records=%d eid_layer=%d" % (
        kind, io_label(io), bd, qc, kv_dim, rope_dim, BS * qc, eid_layer))
    sys.stdout.flush()
    proc = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True)
    rows = []
    for line in proc.stdout:
        sys.stdout.write(line)
        if line.startswith("[perf]"):
            f = line.split("] ", 1)[1].strip().split(",")
            rows.append(dict(kind=kind, io=io, bd=int(f[0].split("=", 1)[1]), mode=f[1],
                             median_us=float(f[3]), bw=float(f[4]),
                             records=int(f[5]), moved_mb=float(f[6])))
    proc.wait()
    if proc.returncode != 0 or not rows:
        print("[bench][ERROR] point failed: mem=%s io=%s bd=%d" % (kind, io_label(io), bd))
        return None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", type=str, required=True, help="pool server ip:port")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--kinds", type=str, default="host,hbm",
                    help="逗号分隔（host/hbm），按顺序轮跑，server 需以对应 --mem-kind 启动")
    ap.add_argument("--io-sizes", type=str, default="1024,2048,4096,8192", help="逗号分隔：每记录搬运字节数")
    ap.add_argument("--block-dims", type=str, default="1,2,4,8")
    ap.add_argument("--total-mb", type=int, default=128, help="每 launch 总搬运量（MB，各 io 恒定）")
    ap.add_argument("--mode", type=str, default="eager", choices=["eager", "graph", "both"])
    ap.add_argument("--repeat", type=int, default=10)
    ap.add_argument("--eid-layer", type=int, default=0, choices=[0, 1, 2],
                    help="EID 选层（透传子进程；0=直连 1=CLOS plane1 2=CLOS plane2，须与 server 一致）")
    args = ap.parse_args()

    kinds = [k.strip() for k in args.kinds.split(",") if k.strip()]
    ios = [int(x) for x in args.io_sizes.split(",") if x.strip()]
    bds = [int(x) for x in args.block_dims.split(",") if x.strip()]
    total_bytes = args.total_mb * 1024 * 1024
    assert kinds and all(k in ("host", "hbm") for k in kinds), "--kinds 仅支持 host/hbm"
    assert ios and all(io >= 256 and io % 64 == 0 for io in ios), "io size 需 >=256B 且 64B 对齐"
    assert bds and all(bd >= 1 for bd in bds), "block dims must be >= 1"

    all_rows = []
    for kind in kinds:
        if len(kinds) > 1:
            try:
                input("[bench] 请以 --mem-kind %s 启动 server 就绪后回车（本轮 mem=%s）..." % (kind, kind))
            except EOFError:
                print("[bench][ERROR] 非交互环境请分轮跑：--kinds %s" % kind)
                return 1
        for io in ios:
            for bd in bds:
                rows = run_point(kind, io, bd, args.server, args.device, args.mode,
                                 args.repeat, total_bytes, args.eid_layer)
                if rows:
                    all_rows.extend(rows)

    if not all_rows:
        print("[bench][ERROR] 无成功数据点")
        return 1

    print("\n== 统计（IOPS=记录/s，每记录 1 条 WQE；us/wqe=单条 WQE 均摊耗时）==")
    print("%-6s %-6s %-4s %-6s %10s %12s %10s %12s %8s" % (
        "mem", "io", "bd", "mode", "records", "median_us", "us/wqe", "IOPS", "BW_GBps"))
    for r in sorted(all_rows, key=lambda x: (x["kind"], x["io"], x["bd"], x["mode"])):
        t = r["median_us"]
        iops = r["records"] / (t / 1e6)
        print("%-6s %-6s %-4d %-6s %10d %12.1f %10.3f %11.2fM %8.2f" % (
            r["kind"], io_label(r["io"]), r["bd"], r["mode"], r["records"], t,
            t / r["records"], iops / 1e6, r["bw"]))

    if "host" in kinds and "hbm" in kinds:
        print("\n== host/hbm 带宽比（<1：host 受介质/链路封顶）==")
        hbm_map = {(r["io"], r["bd"], r["mode"]): r for r in all_rows if r["kind"] == "hbm"}
        for r in sorted((x for x in all_rows if x["kind"] == "host"),
                        key=lambda x: (x["io"], x["bd"], x["mode"])):
            ref = hbm_map.get((r["io"], r["bd"], r["mode"]))
            if ref is not None and ref["bw"] > 0:
                print("mem=host io=%s bd=%d mode=%s: host/hbm BW = %.2f (%.2f / %.2f GB/s)" % (
                    io_label(r["io"]), r["bd"], r["mode"], r["bw"] / ref["bw"], r["bw"], ref["bw"]))

    print("[bench] done. 点数=%d（失败点已在上文标注）" % len(all_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
