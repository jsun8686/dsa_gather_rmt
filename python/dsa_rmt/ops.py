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

_DTYPE_PAIRS = {(torch.float16, torch.float16), (torch.bfloat16, torch.bfloat16),
                (torch.int8, torch.bfloat16)}

# status 槽池：device index -> [base_addr, cursor]；图外首次分配后地址终身固定
_STATUS_POOL = {}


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


class DsaRmtOpStatus(NamedTuple):
    """submit 返回的等待句柄：status 基址 + 核数（*_result 入参）。"""
    status_addr: int
    block_dim: int


def _elem_size(dt):
    return 1 if dt == torch.int8 else 2


def _validate(resident_kv_cache, resident_rope_cache, resident_block_table, host_block_table,
              request_pool_indices, topk_token_positions, resident_slots, miss_mask, block_size,
              num_requests, rmt_mc_list, rmt_mc_index, rmt_kv_addr, rmt_rope_addr):
    """全量校验（gather 张量面）；返回 launch 所需推导量。"""
    bs = int(block_size)
    nreq = int(num_requests)
    if bs <= 0 or nreq <= 0:
        raise ValueError("block_size/num_requests must be positive")
    for t, name in ((resident_kv_cache, "resident_kv_cache"), (resident_rope_cache, "resident_rope_cache")):
        if t.dim() != 4 or t.shape[2] != 1:
            raise ValueError("%s: shape must be [P, block_size, 1, dim], got %s" % (name, tuple(t.shape)))
        if t.shape[1] != bs:
            raise ValueError("%s: shape[1]=%d != block_size %d" % (name, t.shape[1], bs))
        if not t.is_contiguous():
            raise ValueError("%s: must be contiguous" % name)
    kv_dt, rope_dt = resident_kv_cache.dtype, resident_rope_cache.dtype
    if (kv_dt, rope_dt) not in _DTYPE_PAIRS:
        raise TypeError("dtype pair must be fp16/fp16, bf16/bf16 or int8+bf16, got %s/%s" % (kv_dt, rope_dt))
    kv_dim = resident_kv_cache.shape[3]
    rope_dim = resident_rope_cache.shape[3]
    kv_elem, rope_elem = _elem_size(kv_dt), _elem_size(rope_dt)
    if kv_dim * kv_elem % 32 != 0 or rope_dim * rope_elem % 32 != 0:
        raise ValueError("kv/rope record bytes must be 32B aligned: %dx%d / %dx%d" % (
            kv_dim, kv_elem, rope_dim, rope_elem))
    resident_blk_num = resident_kv_cache.shape[0]
    if resident_rope_cache.shape[0] != resident_blk_num:
        raise ValueError("resident pools block num mismatch: %d vs %d" % (
            resident_blk_num, resident_rope_cache.shape[0]))
    for t, name in ((resident_block_table, "resident_block_table"), (host_block_table, "host_block_table"),
                    (request_pool_indices, "request_pool_indices"),
                    (topk_token_positions, "topk_token_positions"), (resident_slots, "resident_slots"),
                    (miss_mask, "miss_mask")):
        if t.dtype != torch.int32:
            raise TypeError("%s: dtype must be int32, got %s" % (name, t.dtype))
        if not t.is_contiguous():
            raise ValueError("%s: must be contiguous" % name)
    for t, name in ((rmt_mc_list, "rmt_mc_list"), (rmt_mc_index, "rmt_mc_index"),
                    (rmt_kv_addr, "rmt_kv_addr"), (rmt_rope_addr, "rmt_rope_addr")):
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
    if rmt_rope_addr.shape[0] != host_blk_num:
        raise ValueError("rmt_kv/rope_addr tables length %d/%d inconsistent" % (
            host_blk_num, rmt_rope_addr.shape[0]))
    if rmt_mc_index.shape[0] != host_blk_num:
        raise ValueError("rmt_mc_index length %d != host_blk_num %d" % (
            rmt_mc_index.shape[0], host_blk_num))
    tensors = (resident_kv_cache, resident_rope_cache, resident_block_table, host_block_table,
               request_pool_indices, topk_token_positions, resident_slots, miss_mask,
               rmt_mc_list, rmt_mc_index, rmt_kv_addr, rmt_rope_addr)
    for t in tensors:
        if t.device != resident_kv_cache.device:
            raise ValueError("all tensors must be on %s, got %s" % (resident_kv_cache.device, t.device))
    return bs, nreq, kv_dim, rope_dim, kv_elem, rope_elem, resident_blk_num, host_blk_num


def npu_dsa_gather_rmt_submit(resident_kv_cache, resident_rope_cache, resident_block_table,
                              host_block_table, request_pool_indices, topk_token_positions,
                              resident_slots, miss_mask, block_size, num_requests,
                              rmt_mc_list, rmt_mc_index, rmt_kv_addr, rmt_rope_addr):
    """dsa_gather_rmt 纯提交：launch 到当前流，返回等待句柄。

    并行核数由 rmt_mc_list 长度决定（= 建链 n_cores）。
    """
    bs, nreq, kv_dim, rope_dim, kv_elem, rope_elem, res_blk, host_blk = _validate(
        resident_kv_cache, resident_rope_cache, resident_block_table, host_block_table,
        request_pool_indices, topk_token_positions, resident_slots, miss_mask, block_size, num_requests,
        rmt_mc_list, rmt_mc_index, rmt_kv_addr, rmt_rope_addr)
    bd = int(rmt_mc_list.shape[0])
    st = _acquire_status(resident_kv_cache.device, bd)
    stream = torch.npu.current_stream().npu_stream
    _dsa_rmt.gather_submit(
        resident_kv_cache.data_ptr(), resident_rope_cache.data_ptr(), resident_block_table.data_ptr(),
        host_block_table.data_ptr(), request_pool_indices.data_ptr(), topk_token_positions.data_ptr(),
        resident_slots.data_ptr(), miss_mask.data_ptr(), rmt_mc_list.data_ptr(),
        rmt_mc_index.data_ptr(), rmt_kv_addr.data_ptr(), rmt_rope_addr.data_ptr(), st, nreq,
        topk_token_positions.shape[1], bs, kv_dim, rope_dim, kv_elem, rope_elem,
        host_block_table.shape[0], host_block_table.shape[1], resident_block_table.shape[1],
        host_blk, res_blk, stream, bd)
    return DsaRmtOpStatus(st, bd)


def npu_dsa_scatter_rmt_submit(src_kv, src_rope, src_blk_list, dst_blk_list,
                               rmt_mc_list, rmt_mc_index, rmt_kv_addr, rmt_rope_addr):
    """dsa_scatter_rmt 纯提交（块表驱动）：按拷贝清单整块写入远端内存池。

    src_kv/src_rope 为设备侧源物理块池（[P_src, block_size, 1, dim]，双池同块索引）；
    拷贝清单 src_blk_list[i] → dst_blk_list[i]（分配器给定）；rmt_kv_addr/rmt_rope_addr
    为目标块远端基址表（[P_dst]，rmt_mc_index 为目标块所在段号表）。
    并行核数由 rmt_mc_list 长度决定（= 建链 n_cores）。
    """
    for t, name in ((src_kv, "src_kv"), (src_rope, "src_rope")):
        if t.dim() != 4 or t.shape[2] != 1:
            raise ValueError("%s: shape must be [P, block_size, 1, dim], got %s" % (name, tuple(t.shape)))
        if not t.is_contiguous():
            raise ValueError("%s: must be contiguous" % name)
    kv_dt, rope_dt = src_kv.dtype, src_rope.dtype
    if (kv_dt, rope_dt) not in _DTYPE_PAIRS:
        raise TypeError("dtype pair must be fp16/fp16, bf16/bf16 or int8+bf16, got %s/%s" % (kv_dt, rope_dt))
    src_blk_num = src_kv.shape[0]
    if src_rope.shape[0] != src_blk_num:
        raise ValueError("src pools block num mismatch: %d vs %d" % (src_blk_num, src_rope.shape[0]))
    bs = int(src_kv.shape[1])
    if src_rope.shape[1] != bs:
        raise ValueError("src pools block size mismatch: %d vs %d" % (bs, src_rope.shape[1]))
    kv_dim, rope_dim = src_kv.shape[3], src_rope.shape[3]
    kv_elem, rope_elem = _elem_size(kv_dt), _elem_size(rope_dt)
    if kv_dim * kv_elem % 32 != 0 or rope_dim * rope_elem % 32 != 0:
        raise ValueError("kv/rope record bytes must be 32B aligned: %dx%d / %dx%d" % (
            kv_dim, kv_elem, rope_dim, rope_elem))
    for t, name in ((src_blk_list, "src_blk_list"), (dst_blk_list, "dst_blk_list")):
        if t.dtype != torch.int32:
            raise TypeError("%s: dtype must be int32, got %s" % (name, t.dtype))
        if t.dim() != 1 or not t.is_contiguous():
            raise ValueError("%s: must be contiguous 1-D" % name)
    blk_cnt = int(src_blk_list.shape[0])
    if blk_cnt <= 0 or dst_blk_list.shape[0] != blk_cnt:
        raise ValueError("copy list length mismatch: src=%d dst=%d" % (blk_cnt, dst_blk_list.shape[0]))
    for t, name in ((rmt_mc_list, "rmt_mc_list"), (rmt_mc_index, "rmt_mc_index"),
                    (rmt_kv_addr, "rmt_kv_addr"), (rmt_rope_addr, "rmt_rope_addr")):
        if t.dtype != torch.int64:
            raise TypeError("%s: dtype must be int64, got %s" % (name, t.dtype))
        if t.dim() != 1 or not t.is_contiguous():
            raise ValueError("%s: must be contiguous 1-D" % name)
    dst_blk_num = int(rmt_kv_addr.shape[0])
    if rmt_rope_addr.shape[0] != dst_blk_num or rmt_mc_index.shape[0] != dst_blk_num:
        raise ValueError("rmt table length inconsistent: kv=%d rope=%d index=%d" % (
            dst_blk_num, rmt_rope_addr.shape[0], rmt_mc_index.shape[0]))
    bd = int(rmt_mc_list.shape[0])
    if bd <= 0:
        raise ValueError("rmt_mc_list must not be empty")
    tensors = (src_kv, src_rope, src_blk_list, dst_blk_list,
               rmt_mc_list, rmt_mc_index, rmt_kv_addr, rmt_rope_addr)
    for t in tensors:
        if t.device != src_kv.device:
            raise ValueError("all tensors must be on %s, got %s" % (src_kv.device, t.device))
    st = _acquire_status(src_kv.device, bd)
    stream = torch.npu.current_stream().npu_stream
    _dsa_rmt.scatter_submit(src_kv.data_ptr(), src_rope.data_ptr(), src_blk_list.data_ptr(),
                            dst_blk_list.data_ptr(), rmt_mc_list.data_ptr(), rmt_mc_index.data_ptr(),
                            rmt_kv_addr.data_ptr(), rmt_rope_addr.data_ptr(), st, blk_cnt, bs,
                            kv_dim, rope_dim, kv_elem, rope_elem, src_blk_num, dst_blk_num,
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
