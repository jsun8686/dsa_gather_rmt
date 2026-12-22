/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * AIV 内核公共部分（SIMT 单一模型）：状态页协议常量 + c310 收尾屏障。
 * 约束：每个编译单元只定义一个 kernel（fatbin 工具链）。
 */

#ifndef DSA_RMT_KERNEL_COMMON_H
#define DSA_RMT_KERNEL_COMMON_H

#include "kernel_operator.h"

#include "common/dsa_rmt_types.h"

using namespace AscendC;

// 状态页协议（布局与语义见 common/dsa_rmt_types.h 头注释，host 内核两端一致）
constexpr uint64_t DSA_RMT_STATUS_PENDING = 0;
constexpr uint64_t DSA_RMT_STAGE_ENTRY_ALIVE = 0xE1;  // 入口活性回声（诊断瞬态，被 E2 覆盖）
constexpr uint64_t DSA_RMT_STAGE_INIT_OK = 0xE2;
constexpr uint64_t DSA_RMT_STAGE_QUEUE_OK = 0xE3;
constexpr uint64_t DSA_RMT_STAGE_COMMIT_OK = 0xE4;

// c310 收尾屏障：状态页标量 GM store 落可见（内核退出前最后一道）
static inline __aicore__ void DsaRmtKernelEpilogue()
{
#ifdef __DAV_C310__
    dsb(mem_dsb_t::DSB_ALL);
    dci();
#endif
}

#endif
