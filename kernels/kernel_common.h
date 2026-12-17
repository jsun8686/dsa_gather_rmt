/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 */

#ifndef DSA_RMT_KERNEL_COMMON_H
#define DSA_RMT_KERNEL_COMMON_H

#include "kernel_operator.h"
#include "asccomm/asccomm.h"

#include "common/dsa_rmt_types.h"

using namespace AscendC;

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
    DataCopy(gm, w.ub, 8);
    SetFlag<HardEvent::MTE3_S>(evtMte3S);
    WaitFlag<HardEvent::MTE3_S>(evtMte3S);
}

static inline __aicore__ void DsaRmtStatusSet(DsaRmtStatusWriter &w, uint32_t idx, uint64_t value)
{
    if (w.gmAddr == 0) {
        return;
    }
    w.ub(idx) = value;
    DsaRmtStatusFlush(w);
}

static inline __aicore__ void DsaRmtStatusFinish(DsaRmtStatusWriter &w, uint64_t errCode)
{
    DsaRmtStatusSet(w, 0, (1ULL << 32) | (errCode & 0xFFFFFFFFULL));
}

static inline __aicore__ void DsaRmtKernelEpilogue()
{
#ifdef __DAV_C310__
    dsb(mem_dsb_t::DSB_ALL);
    dci();
#else
#warning "__DAV_C310__ NOT defined: DsaRmtKernelEpilogue is EMPTY (scalar GM stores will not be flushed)"
#endif
}

#endif
