# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
"""dsa_rmt：远端内存算子包（dsa_gather_rmt 批量读 / dsa_scatter_rmt 批量写）。

组件：
  ops.py   —— torch 层两件套原语（submit 纯提交/result 纯读校验）+ 状态页池
  pool.py  —— RmtPool 会话生命周期（握手建链 / 表固化 / 分片 scatter / 销毁）
"""

from .ops import load_dsa_rmt_ops, npu_dsa_gather_rmt_submit, npu_dsa_gather_rmt_result
from .ops import npu_dsa_scatter_rmt_submit, npu_dsa_scatter_rmt_result
from .pool import RmtPool

__all__ = [
    "load_dsa_rmt_ops",
    "npu_dsa_gather_rmt_submit",
    "npu_dsa_gather_rmt_result",
    "npu_dsa_scatter_rmt_submit",
    "npu_dsa_scatter_rmt_result",
    "RmtPool",
]
