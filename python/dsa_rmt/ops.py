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
              num_requests, rmt_multi_channels, rmt_channel_idx, rmt_kv_addr, rmt_rope_addr, block_dim=1):
    """全量校验（gather 张量面）；返回 launch 所需推导量。"""
    bs = int(block_size)
    nreq = int(num_requests)
    if bs <= 0 or nreq <= 0 or int(block_dim) <= 0:
        raise ValueError("block_size/num_requests/block_dim must be positive")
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
    for t, name in ((rmt_multi_channels, "rmt_multi_channels"), (rmt_channel_idx, "rmt_channel_idx"),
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
    if rmt_channel_idx.shape[0] != host_blk_num:
        raise ValueError("rmt_channel_idx length %d != host_blk_num %d" % (
            rmt_channel_idx.shape[0], host_blk_num))
    if rmt_multi_channels.shape[0] != int(block_dim):
        raise ValueError("rmt_multi_channels length %d != block_dim %d (re-link pool with "
                         "n_cores=block_dim)" % (rmt_multi_channels.shape[0], int(block_dim)))
    tensors = (resident_kv_cache, resident_rope_cache, resident_block_table, host_block_table,
               request_pool_indices, topk_token_positions, resident_slots, miss_mask,
               rmt_multi_channels, rmt_channel_idx, rmt_kv_addr, rmt_rope_addr)
    for t in tensors:
        if t.device != resident_kv_cache.device:
            raise ValueError("all tensors must be on %s, got %s" % (resident_kv_cache.device, t.device))
    return bs, nreq, kv_dim, rope_dim, kv_elem, rope_elem, resident_blk_num, host_blk_num


def npu_dsa_gather_rmt_submit(resident_kv_cache, resident_rope_cache, resident_block_table,
                              host_block_table, request_pool_indices, topk_token_positions,
                              resident_slots, miss_mask, block_size, num_requests,
                              rmt_multi_channels, rmt_channel_idx, rmt_kv_addr,
                              rmt_rope_addr, block_dim=1):
    """dsa_gather_rmt 纯提交：launch 到当前流，返回等待句柄。"""
    bs, nreq, kv_dim, rope_dim, kv_elem, rope_elem, res_blk, host_blk = _validate(
        resident_kv_cache, resident_rope_cache, resident_block_table, host_block_table,
        request_pool_indices, topk_token_positions, resident_slots, miss_mask, block_size, num_requests,
        rmt_multi_channels, rmt_channel_idx, rmt_kv_addr, rmt_rope_addr, block_dim=int(block_dim))
    st = _acquire_status(resident_kv_cache.device, int(block_dim))
    stream = torch.npu.current_stream().npu_stream
    _dsa_rmt.gather_submit(
        resident_kv_cache.data_ptr(), resident_rope_cache.data_ptr(), resident_block_table.data_ptr(),
        host_block_table.data_ptr(), request_pool_indices.data_ptr(), topk_token_positions.data_ptr(),
        resident_slots.data_ptr(), miss_mask.data_ptr(), rmt_multi_channels.data_ptr(),
        rmt_channel_idx.data_ptr(), rmt_kv_addr.data_ptr(), rmt_rope_addr.data_ptr(), st, nreq,
        topk_token_positions.shape[1], bs, kv_dim, rope_dim, kv_elem, rope_elem,
        host_block_table.shape[0], host_block_table.shape[1], resident_block_table.shape[1],
        host_blk, res_blk, stream, int(block_dim))
    return DsaRmtOpStatus(st, int(block_dim))


def npu_dsa_scatter_rmt_submit(src, rmt_multi_channels, rmt_seg_base, row_lo, row_cnt, row_bytes,
                               layer_num=1, per_layer_seg_rows=0, src_layer_stride=0, stripe_rows=1,
                               node_num=1, block_dim=1):
    """dsa_scatter_rmt 纯提交（地址级：src 为连续行流张量/指针，表为 int64 device 表）。

    src 语义 = 本次调用区域的第 0 行（row_lo 相对寻址）；layer_num 层共享行区间，
    层距 src_layer_stride（0 表示单层/无层距）。图外一次性导出语义（内部不清零
    状态槽之外的 device 状态）。
    """
    if int(block_dim) <= 0:
        raise ValueError("block_dim must be positive")
    for t, name in ((rmt_multi_channels, "rmt_multi_channels"), (rmt_seg_base, "rmt_seg_base")):
        if t.dtype != torch.int64:
            raise TypeError("%s: dtype must be int64, got %s" % (name, t.dtype))
        if not t.is_contiguous():
            raise ValueError("%s: must be contiguous" % name)
    if rmt_multi_channels.shape[0] != int(block_dim):
        raise ValueError("rmt_multi_channels length %d != block_dim %d" % (
            rmt_multi_channels.shape[0], int(block_dim)))
    if rmt_seg_base.shape[0] != int(node_num):
        raise ValueError("rmt_seg_base length %d != node_num %d" % (rmt_seg_base.shape[0], int(node_num)))
    if row_bytes <= 0 or row_bytes % 128 != 0:
        raise ValueError("row_bytes must be positive and 128B aligned")
    if row_cnt <= 0:
        raise ValueError("row_cnt must be positive")
    per_seg = int(per_layer_seg_rows) if per_layer_seg_rows else int(row_cnt)
    stride = int(src_layer_stride) if src_layer_stride else int(row_cnt) * row_bytes
    dev = src.device if hasattr(src, "device") else rmt_multi_channels.device
    st = _acquire_status(dev, int(block_dim))
    stream = torch.npu.current_stream().npu_stream
    _dsa_rmt.scatter_submit(rmt_multi_channels.data_ptr(), rmt_seg_base.data_ptr(), per_seg, row_bytes,
                            int(row_lo), int(row_cnt), int(layer_num), _ptr(src), stride,
                            int(stripe_rows), int(node_num), st, stream, int(block_dim))
    return DsaRmtOpStatus(st, int(block_dim))


def _ptr(x) -> int:
    """tensor（含 data_ptr）或已是指针 int → device 地址"""
    if isinstance(x, int):
        return x
    dp = getattr(x, "data_ptr", None)
    if dp is None:
        raise TypeError("expect tensor or int address, got {}".format(type(x)))
    return dp()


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
