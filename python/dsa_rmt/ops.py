# coding=utf-8
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
"""dsa_rmt torch 层原语（两件套，torch_npu 属性挂载）。

  submit：纯提交（校验 → 池化 status 槽 → launch），立即返回——capture 天然安全
          （无 host 阻塞/无 malloc），NPUGraph 捕获区间内调用本层即可。
  result：纯读（零等待零同步——调用方须已 torch.npu.synchronize()）：逐核 peek
          status，完成位契约校验 + 错误码校验。

调用纪律：
  eager 语义 = 调用方显式三件组合：h = submit(...) → torch.npu.synchronize() → result(h)；
  图模式：① warmup 图外首跑（fatbin lazy load 已由外层 eager 首跑覆盖）；
  ② 捕获区间只调 submit；③ 回放后 synchronize → result 校验。
"""

from typing import NamedTuple

import torch
import torch_npu

import dsa_rmt_ext._dsa_rmt as _dsa_rmt

_STATUS_POOL_SLOTS = 48  # 每 device 池化槽数（64B/槽；block_dim 单次全占池深）

# gather 解析工作区（SIMT 逐记录轮次结构；口径与 common/dsa_rmt_types.h DSA_SIMT_* 同源）
_WS_CTX_BYTES = 256        # slice 头部 ctx 区
_WS_ENTRY_BYTES = 24       # 清单条目 {dst, blkOff, pairLen}
_WS_LIST_CAP = 262144      # 清单条目上限（超此值多 chunk 逐 chunk 复用——契约注记）

_DTYPES = {torch.float16, torch.bfloat16, torch.int8}  # 单记录单 dtype

# status 槽池：device index -> [base_addr, cursor]；图外首次分配后地址终身固定
_STATUS_POOL = {}

# gather 工作区池：(device index, block_dim) -> [base_addr, total_bytes]；
# 按 pair 数与整块字节数动态定容，需求增长时重分配（地址变更由 ctx 指纹机制覆盖）
_WORKSPACE_POOL = {}


def _acquire_status(device, block_dim):
    key = device.index if device.index is not None else torch.npu.current_device()
    pool = _STATUS_POOL.get(key)
    if pool is None:
        pool = [_dsa_rmt.alloc_status(_STATUS_POOL_SLOTS), 0]
        _STATUS_POOL[key] = pool
    if pool[1] + block_dim > _STATUS_POOL_SLOTS:
        pool[1] = 0  # 环形回卷（内核 StatusInit 每次启动重置槽，回卷安全）
    addr = pool[0] + pool[1] * 64
    pool[1] = (pool[1] + block_dim) % _STATUS_POOL_SLOTS
    return addr


def _acquire_workspace(device, block_dim, pairs):
    """gather 工作区（slice = ctx + 清单，按 pair 数定容、按需增长；图捕获安全：
    捕获期需求与 warmup 一致，命中既有分配零拷贝）。返回 (基址, slice 字节数)。"""
    key = (device.index if device.index is not None else torch.npu.current_device(), block_dim)
    slice_bytes = _WS_CTX_BYTES + min(pairs, _WS_LIST_CAP) * _WS_ENTRY_BYTES
    total_bytes = slice_bytes * block_dim
    pool = _WORKSPACE_POOL.get(key)
    if pool is None or pool[1] < total_bytes:
        pool = [_dsa_rmt.alloc_workspace(total_bytes), total_bytes]
        _WORKSPACE_POOL[key] = pool
    return pool[0], pool[1] // block_dim


class DsaRmtOpStatus(NamedTuple):
    """submit 返回的等待句柄：status 基址 + 核数（*_result 入参）。"""
    status_addr: int
    block_dim: int


def _elem_size(dt):
    return 1 if dt == torch.int8 else 2


def _validate(resident_kv, resident_block_table, host_block_table, request_pool_indices,
              topk_token_positions, resident_slots, miss_mask, block_size,
              num_requests, rmt_mc_list, rmt_mc_index, rmt_kv_addr):
    """全量校验（gather 张量面）；返回 launch 所需推导量。"""
    bs = int(block_size)
    nreq = int(num_requests)
    if bs <= 0 or nreq <= 0:
        raise ValueError("block_size/num_requests must be positive")
    if bs & (bs - 1) != 0:
        raise ValueError("block_size must be a power of 2 (kernel shift addressing), got %d" % bs)
    if resident_kv.dim() != 4 or resident_kv.shape[2] != 1:
        raise ValueError("resident_kv: shape must be [P, block_size, 1, kv_dim], got %s" % (
            tuple(resident_kv.shape)))
    if resident_kv.shape[1] != bs:
        raise ValueError("resident_kv: shape[1]=%d != block_size %d" % (
            resident_kv.shape[1], bs))
    if not resident_kv.is_contiguous():
        raise ValueError("resident_kv: must be contiguous")
    if resident_kv.dtype not in _DTYPES:
        raise TypeError("dtype must be fp16/bf16/int8, got %s" % resident_kv.dtype)
    kv_dim = resident_kv.shape[3]
    kv_elem = _elem_size(resident_kv.dtype)
    if kv_dim * kv_elem % 32 != 0:
        raise ValueError("kv record bytes must be 32B aligned: %dx%d" % (kv_dim, kv_elem))
    resident_blk_num = resident_kv.shape[0]
    for t, name in ((resident_block_table, "resident_block_table"), (host_block_table, "host_block_table"),
                    (request_pool_indices, "request_pool_indices"),
                    (topk_token_positions, "topk_token_positions"), (resident_slots, "resident_slots"),
                    (miss_mask, "miss_mask")):
        if t.dtype != torch.int32:
            raise TypeError("%s: dtype must be int32, got %s" % (name, t.dtype))
        if not t.is_contiguous():
            raise ValueError("%s: must be contiguous" % name)
    for t, name in ((rmt_mc_list, "rmt_mc_list"), (rmt_mc_index, "rmt_mc_index"),
                    (rmt_kv_addr, "rmt_kv_addr")):
        if t.dtype != torch.int64:
            raise TypeError("%s: dtype must be int64, got %s" % (name, t.dtype))
        if not t.is_contiguous():
            raise ValueError("%s: must be contiguous" % name)
    if topk_token_positions.dim() != 2 or resident_slots.shape != topk_token_positions.shape or \
            miss_mask.shape != topk_token_positions.shape:
        raise ValueError("topk/slots/mask shape mismatch: %s/%s/%s" % (
            tuple(topk_token_positions.shape), tuple(resident_slots.shape), tuple(miss_mask.shape)))
    if topk_token_positions.shape[0] != nreq or request_pool_indices.shape != (nreq,) or \
            resident_block_table.shape[0] != nreq:
        raise ValueError("num_requests=%d inconsistent: pool_indices=%s, resident_table=%s, topk rows=%d" % (
            nreq, tuple(request_pool_indices.shape), tuple(resident_block_table.shape),
            topk_token_positions.shape[0]))
    host_blk_num = rmt_kv_addr.shape[0]
    if rmt_mc_index.shape[0] != host_blk_num:
        raise ValueError("rmt_mc_index length %d != host_blk_num %d" % (
            rmt_mc_index.shape[0], host_blk_num))
    tensors = (resident_kv, resident_block_table, host_block_table, request_pool_indices,
               topk_token_positions, resident_slots, miss_mask, rmt_mc_list, rmt_mc_index, rmt_kv_addr)
    for t in tensors:
        if t.device != resident_kv.device:
            raise ValueError("all tensors must be on %s, got %s" % (resident_kv.device, t.device))
    return bs, nreq, kv_dim, kv_elem, resident_blk_num, host_blk_num


def npu_dsa_gather_rmt_submit(resident_kv, resident_block_table, host_block_table,
                              request_pool_indices, topk_token_positions, resident_slots, miss_mask,
                              block_size, num_requests, rmt_mc_list, rmt_mc_index, rmt_kv_addr,
                              n_channels=1):
    """dsa_gather_rmt 纯提交：launch 到当前流，返回等待句柄。

    resident_kv 为目标 KV 物理块池（[P, block_size, 1, kv_dim]，rope 融入：
    kv_dim = kv 在前、rope 拼接在后的整条记录元素数）。
    rmt_mc_list 为平铺实体表 [n_cores*n_channels]（每实体恒 1 通道，Plan B）；
    并行核数 = len/n_channels。
    """
    bs, nreq, kv_dim, kv_elem, res_blk, host_blk = _validate(
        resident_kv, resident_block_table, host_block_table, request_pool_indices,
        topk_token_positions, resident_slots, miss_mask, block_size, num_requests,
        rmt_mc_list, rmt_mc_index, rmt_kv_addr)
    mc_cnt = int(rmt_mc_list.shape[0])
    if n_channels < 1 or mc_cnt % n_channels != 0:
        raise ValueError("rmt_mc_list length %d not divisible by n_channels=%d" % (mc_cnt, n_channels))
    bd = mc_cnt // n_channels
    st = _acquire_status(resident_kv.device, bd)
    pairs = nreq * int(topk_token_positions.shape[1])
    ws, ws_slice = _acquire_workspace(resident_kv.device, bd, pairs)
    stream = torch.npu.current_stream().npu_stream
    _dsa_rmt.gather_submit(
        resident_kv.data_ptr(), resident_block_table.data_ptr(), host_block_table.data_ptr(),
        request_pool_indices.data_ptr(), topk_token_positions.data_ptr(), resident_slots.data_ptr(),
        miss_mask.data_ptr(), rmt_mc_list.data_ptr(), rmt_mc_index.data_ptr(), rmt_kv_addr.data_ptr(),
        st, ws, ws_slice, nreq, topk_token_positions.shape[1], bs, kv_dim, kv_elem,
        host_block_table.shape[0], host_block_table.shape[1], resident_block_table.shape[1],
        host_blk, res_blk, stream, bd, n_channels)
    return DsaRmtOpStatus(st, bd)


def npu_dsa_scatter_rmt_submit(src_kv, src_blk_list, dst_blk_list,
                               rmt_mc_list, rmt_mc_index, rmt_kv_addr):
    """dsa_scatter_rmt 纯提交（块表驱动）：按拷贝清单整块写入远端内存池。

    src_kv 为设备侧源 KV 物理块池（[P_src, block_size, 1, kv_dim]，rope 融入）；
    拷贝清单 src_blk_list[i] → dst_blk_list[i]（分配器给定）；rmt_kv_addr 为
    目标块远端 kv 区基址表（[P_dst]，rmt_mc_index 为目标块所在段号表）。
    并行核数由 rmt_mc_list 长度决定（= 建链 n_cores）。
    """
    if src_kv.dim() != 4 or src_kv.shape[2] != 1:
        raise ValueError("src_kv: shape must be [P, block_size, 1, kv_dim], got %s" % (
            tuple(src_kv.shape)))
    if not src_kv.is_contiguous():
        raise ValueError("src_kv: must be contiguous")
    if src_kv.dtype not in _DTYPES:
        raise TypeError("dtype must be fp16/bf16/int8, got %s" % src_kv.dtype)
    src_blk_num = src_kv.shape[0]
    bs = int(src_kv.shape[1])
    kv_dim = src_kv.shape[3]
    kv_elem = _elem_size(src_kv.dtype)
    if kv_dim * kv_elem % 32 != 0:
        raise ValueError("kv record bytes must be 32B aligned: %dx%d" % (kv_dim, kv_elem))
    for t, name in ((src_blk_list, "src_blk_list"), (dst_blk_list, "dst_blk_list")):
        if t.dtype != torch.int32:
            raise TypeError("%s: dtype must be int32, got %s" % (name, t.dtype))
        if t.dim() != 1 or not t.is_contiguous():
            raise ValueError("%s: must be contiguous 1-D" % name)
    blk_cnt = int(src_blk_list.shape[0])
    if blk_cnt <= 0 or dst_blk_list.shape[0] != blk_cnt:
        raise ValueError("copy list length mismatch: src=%d dst=%d" % (blk_cnt, dst_blk_list.shape[0]))
    for t, name in ((rmt_mc_list, "rmt_mc_list"), (rmt_mc_index, "rmt_mc_index"),
                    (rmt_kv_addr, "rmt_kv_addr")):
        if t.dtype != torch.int64:
            raise TypeError("%s: dtype must be int64, got %s" % (name, t.dtype))
        if t.dim() != 1 or not t.is_contiguous():
            raise ValueError("%s: must be contiguous 1-D" % name)
    dst_blk_num = int(rmt_kv_addr.shape[0])
    if rmt_mc_index.shape[0] != dst_blk_num:
        raise ValueError("rmt table length inconsistent: kv=%d index=%d" % (
            dst_blk_num, rmt_mc_index.shape[0]))
    bd = int(rmt_mc_list.shape[0])
    if bd <= 0:
        raise ValueError("rmt_mc_list must not be empty")
    tensors = (src_kv, src_blk_list, dst_blk_list, rmt_mc_list, rmt_mc_index, rmt_kv_addr)
    for t in tensors:
        if t.device != src_kv.device:
            raise ValueError("all tensors must be on %s, got %s" % (src_kv.device, t.device))
    st = _acquire_status(src_kv.device, bd)
    stream = torch.npu.current_stream().npu_stream
    _dsa_rmt.scatter_submit(src_kv.data_ptr(), src_blk_list.data_ptr(), dst_blk_list.data_ptr(),
                            rmt_mc_list.data_ptr(), rmt_mc_index.data_ptr(), rmt_kv_addr.data_ptr(),
                            st, blk_cnt, bs, kv_dim, kv_elem, src_blk_num, dst_blk_num,
                            stream, bd)
    return DsaRmtOpStatus(st, bd)


def npu_dsa_gather_rmt_result(handle):
    """gather 结果校验（纯读；调用方须已 synchronize）。"""
    _check_slots("npu_dsa_gather_rmt", handle)


def npu_dsa_scatter_rmt_result(handle):
    """scatter 结果校验（纯读；调用方须已 synchronize 或 wait 完成）。"""
    _check_slots("npu_dsa_scatter_rmt", handle)


def _check_slots(opName, handle):
    for i in range(handle.block_dim):
        v = _dsa_rmt.peek_status(handle.status_addr + i * 64)
        if v == 0xFFFFFFFFFFFFFFFF:
            raise RuntimeError("%s core %d peek status failed (memcpy error)" % (opName, i))
        if (v >> 32) != 1:
            raise RuntimeError("%s core %d not finished (synchronize before result)" % (opName, i))
        rc = v & 0xFFFFFFFF
        if rc != 0:
            raise RuntimeError("%s kernel failed (core %d) rc=0x%x" % (opName, i, rc))


def load_dsa_rmt_ops():
    """幂等挂载两件套原语到 torch_npu（对齐生产 custom_op_loader 属性挂载形态）。"""
    for name, fn in (("npu_dsa_gather_rmt_submit", npu_dsa_gather_rmt_submit),
                     ("npu_dsa_gather_rmt_result", npu_dsa_gather_rmt_result),
                     ("npu_dsa_scatter_rmt_submit", npu_dsa_scatter_rmt_submit),
                     ("npu_dsa_scatter_rmt_result", npu_dsa_scatter_rmt_result)):
        if not hasattr(torch_npu, name):
            setattr(torch_npu, name, fn)
    return torch_npu.npu_dsa_gather_rmt_submit
