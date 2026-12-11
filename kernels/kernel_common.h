/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * AIV 内核公共部分：状态页写回（UB+MTE3）/ c310 收尾 flush / 行→段映射。
 * 通信面统一 asc::asccomm 批量接口（make_batch_handle/get_handle_ref/read_nbi/
 * write_nbi/batch_commit/drain）——批量接口无需 asccomm_init，UB 工作区由
 * make_batch_handle 绑定。约束：每个编译单元只定义一个 kernel（fatbin 工具链）。
 *
 * 状态页协议见 common/dsa_rmt_types.h（内核/host 两端一致）。
 */

#ifndef DSA_RMT_KERNEL_COMMON_H
#define DSA_RMT_KERNEL_COMMON_H

#include "kernel_operator.h"
#include "asccomm/asccomm.h"

#include "common/dsa_rmt_types.h"

using namespace AscendC;

// 状态槽协议常量（host 侧 poll 同款判定：非终态低 32 位=阶段码；终态 (1<<32)|errCode）
constexpr uint64_t DSA_RMT_STATUS_PENDING = 0;
constexpr uint64_t DSA_RMT_STAGE_INIT_OK = 0xE2;
constexpr uint64_t DSA_RMT_STAGE_QUEUE_OK = 0xE3;
constexpr uint64_t DSA_RMT_STAGE_COMMIT_OK = 0xE4;

struct DsaRmtStatusWriter {
    TPipe pipe;
    TBuf<TPosition::VECOUT> buf;
    LocalTensor<uint64_t> ub;
    uint64_t gmAddr = 0;
};

static inline __aicore__ void DsaRmtStatusInit(DsaRmtStatusWriter &w, uint64_t statusAddr)
{
    w.gmAddr = statusAddr;
    if (statusAddr == 0) {
        return;
    }
    w.pipe.InitBuffer(w.buf, 64);
    w.ub = w.buf.Get<uint64_t>();
    for (uint32_t i = 0; i < 8; i++) {
        w.ub(i) = 0;
    }
}

static inline __aicore__ void DsaRmtStatusFlush(DsaRmtStatusWriter &w)
{
    if (w.gmAddr == 0) {
        return;
    }
    constexpr TEventID evtSMte3 = 0;
    constexpr TEventID evtMte3S = 1;
    SetFlag<HardEvent::S_MTE3>(evtSMte3);
    WaitFlag<HardEvent::S_MTE3>(evtSMte3);
    GlobalTensor<uint64_t> gm;
    gm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(w.gmAddr), 8);
    DataCopy(gm, w.ub, 8);  // 整页 64B 刷出（8B 分片会互相覆盖 doneSeq）
    SetFlag<HardEvent::MTE3_S>(evtMte3S);
    WaitFlag<HardEvent::MTE3_S>(evtMte3S);
}

// word0/word1 写入 + 整页刷出（协议见 dsa_rmt_types.h）
static inline __aicore__ void DsaRmtStatusSet(DsaRmtStatusWriter &w, uint32_t idx, uint64_t value)
{
    if (w.gmAddr == 0) {
        return;
    }
    w.ub(idx) = value;
    DsaRmtStatusFlush(w);
}

// 终态写回：word0 = (doneSeq=1 << 32) | errCode（host poll 由此判定完成）
static inline __aicore__ void DsaRmtStatusFinish(DsaRmtStatusWriter &w, uint64_t errCode)
{
    DsaRmtStatusSet(w, 0, (1ULL << 32) | (errCode & 0xFFFFFFFFULL));
}

// c310 收尾 flush（950 平台约定，fatbin 纯设备编译需手动补齐）
static inline __aicore__ void DsaRmtKernelEpilogue()
{
#ifdef __DAV_C310__
    dsb(mem_dsb_t::DSB_ALL);
    dci();
#else
#warning "__DAV_C310__ NOT defined: DsaRmtKernelEpilogue is EMPTY (scalar GM stores will not be flushed)"
#endif
}

// 行归属映射（stripe 行交错：全局行 r → 段 (r/stripe)%nodeNum、段内行 (r/stripe)/nodeNum）
static inline __aicore__ uint32_t DsaRmtNodeOf(uint32_t row, uint32_t stripeRows, uint32_t nodeNum)
{
    return (stripeRows == 0) ? 0 : ((row / stripeRows) % nodeNum);
}

static inline __aicore__ uint32_t DsaRmtSegRowOf(uint32_t row, uint32_t stripeRows, uint32_t nodeNum)
{
    return (stripeRows == 0) ? row : ((row / stripeRows) / nodeNum);
}

#endif  // DSA_RMT_KERNEL_COMMON_H
