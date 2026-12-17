/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 */

#include "kernel_common.h"

namespace {

constexpr uint32_t DSA_RMT_BATCH_BUF_SIZE = 2048;
constexpr uint32_t DSA_RMT_BATCH_WQEBB_LIMIT = DSA_RMT_BATCH_BUF_SIZE / 64;
constexpr uint32_t DSA_RMT_BATCH_DRAIN_LIMIT = 512;

constexpr uint32_t DSA_RMT_CHUNK_PAIRS = 1024;
constexpr uint32_t DSA_RMT_UB_TABLE_BUDGET = 192 * 1024;

constexpr asc::wqe_entry DSA_RMT_WQE_NO_CQE = {
    .odr = 5,
    .fence = 1,
    .se = 0,
    .cqe = 0,
    .inline_en = 0,
};
constexpr asc::wqe_entry DSA_RMT_WQE_CQE = {
    .odr = 5,
    .fence = 1,
    .se = 0,
    .cqe = 1,
    .inline_en = 0,
};

struct RmtPairInfo {
    int64_t channelIdx;
    uint64_t dstKvOff;
    GM_ADDR srcKv;
};

static inline __aicore__ uint64_t RmtRoundUp(uint64_t n, uint64_t unit)
{
    return (n + unit - 1) / unit * unit;
}

struct RmtChunkBuf {
    TBuf<TPosition::VECIN> bTopk;
    TBuf<TPosition::VECIN> bSlots;
    TBuf<TPosition::VECIN> bMask;
    LocalTensor<int32_t> topk;
    LocalTensor<int32_t> slots;
    LocalTensor<int32_t> mask;
};

struct RmtUbCache {
    TBuf<TPosition::VECIN> bPool;
    TBuf<TPosition::VECIN> bRes;
    TBuf<TPosition::VECIN> bHost;
    TBuf<TPosition::VECIN> bCh;
    TBuf<TPosition::VECIN> bKv;
    LocalTensor<int32_t> poolIdx;
    LocalTensor<int32_t> resTbl;
    LocalTensor<int32_t> hostTbl;
    LocalTensor<int64_t> chIdx;
    LocalTensor<int64_t> kvAddr;
    RmtChunkBuf a;
    RmtChunkBuf b;
    TBuf<TPosition::VECCALC> bArange;
    TBuf<TPosition::VECCALC> bCmp;
    TBuf<TPosition::VECCALC> bIdx;
    TBuf<TPosition::VECCALC> bCTopk;
    TBuf<TPosition::VECCALC> bCSlots;
    LocalTensor<int32_t> arange;
    LocalTensor<uint8_t> cmpMask;
    LocalTensor<int32_t> hitIdx;
    LocalTensor<int32_t> hitTopk;
    LocalTensor<int32_t> hitSlots;
};

struct RmtPairCache {
    uint32_t reqId = 0xFFFFFFFFU;
    int32_t poolEntry = -1;
    uint32_t srcLogical = 0xFFFFFFFFU;
    int64_t srcKvBase = 0;
    int64_t chIdx = -1;
    uint32_t dstLogical = 0xFFFFFFFFU;
    int32_t dstBlk = -1;
};

static inline __aicore__ void RmtCopyTensor(LocalTensor<int32_t> &dst, uint64_t srcAddr, uint32_t elems)
{
    GlobalTensor<int32_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(srcAddr), elems);
    DataCopy(dst, g, elems);
}

static inline __aicore__ void RmtCopyTensor(LocalTensor<int64_t> &dst, uint64_t srcAddr, uint32_t elems)
{
    GlobalTensor<int64_t> g;
    g.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(srcAddr), elems);
    DataCopy(dst, g, elems);
}

static inline __aicore__ bool RmtUbInit(TPipe &pipe, RmtUbCache &c, const DsaGatherRmtArgs *args)
{
    const uint64_t bases[8] = {args->requestPoolIndices, args->residentBlockTable, args->hostBlockTable,
                               args->rmtChannelIdx, args->rmtKvAddr,
                               args->topkTokenPositions, args->residentSlots, args->missMask};
    for (uint32_t k = 0; k < 8; k++) {
        if (bases[k] & 31ULL) {
            return false;
        }
    }
    const uint64_t poolElems = RmtRoundUp(args->numRequests, 8);
    const uint64_t resElems = RmtRoundUp(static_cast<uint64_t>(args->numRequests) * args->residentTableWidth, 8);
    const uint64_t hostElems = RmtRoundUp(static_cast<uint64_t>(args->hostPoolCapacity) * args->hostTableWidth, 8);
    const uint64_t blkElems = RmtRoundUp(args->hostBlkNum, 4);
    const uint64_t chunkElems = RmtRoundUp(DSA_RMT_CHUNK_PAIRS, 8);
    const uint64_t cmpBytes = RmtRoundUp(chunkElems / 8, 32);
    const uint64_t total = (poolElems + resElems + hostElems) * 4 + blkElems * 8 * 2 + chunkElems * 4 * 3 * 2 +
                           chunkElems * 4 * 4 + cmpBytes;
    if (poolElems == 0 || resElems == 0 || hostElems == 0 || blkElems == 0 || total > DSA_RMT_UB_TABLE_BUDGET) {
        return false;
    }
    pipe.InitBuffer(c.bPool, static_cast<uint32_t>(poolElems * 4));
    pipe.InitBuffer(c.bRes, static_cast<uint32_t>(resElems * 4));
    pipe.InitBuffer(c.bHost, static_cast<uint32_t>(hostElems * 4));
    pipe.InitBuffer(c.bCh, static_cast<uint32_t>(blkElems * 8));
    pipe.InitBuffer(c.bKv, static_cast<uint32_t>(blkElems * 8));
    pipe.InitBuffer(c.a.bTopk, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.a.bSlots, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.a.bMask, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.b.bTopk, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.b.bSlots, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.b.bMask, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.bArange, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.bCmp, static_cast<uint32_t>(cmpBytes));
    pipe.InitBuffer(c.bIdx, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.bCTopk, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.bCSlots, static_cast<uint32_t>(chunkElems * 4));
    c.poolIdx = c.bPool.Get<int32_t>();
    c.resTbl = c.bRes.Get<int32_t>();
    c.hostTbl = c.bHost.Get<int32_t>();
    c.chIdx = c.bCh.Get<int64_t>();
    c.kvAddr = c.bKv.Get<int64_t>();
    c.a.topk = c.a.bTopk.Get<int32_t>();
    c.a.slots = c.a.bSlots.Get<int32_t>();
    c.a.mask = c.a.bMask.Get<int32_t>();
    c.b.topk = c.b.bTopk.Get<int32_t>();
    c.b.slots = c.b.bSlots.Get<int32_t>();
    c.b.mask = c.b.bMask.Get<int32_t>();
    c.arange = c.bArange.Get<int32_t>();
    c.cmpMask = c.bCmp.Get<uint8_t>();
    c.hitIdx = c.bIdx.Get<int32_t>();
    c.hitTopk = c.bCTopk.Get<int32_t>();
    c.hitSlots = c.bCSlots.Get<int32_t>();
    RmtCopyTensor(c.poolIdx, args->requestPoolIndices, static_cast<uint32_t>(poolElems));
    RmtCopyTensor(c.resTbl, args->residentBlockTable, static_cast<uint32_t>(resElems));
    RmtCopyTensor(c.hostTbl, args->hostBlockTable, static_cast<uint32_t>(hostElems));
    RmtCopyTensor(c.chIdx, args->rmtChannelIdx, static_cast<uint32_t>(blkElems));
    RmtCopyTensor(c.kvAddr, args->rmtKvAddr, static_cast<uint32_t>(blkElems));
    for (uint32_t k = 0; k < chunkElems; k++) {
        c.arange.SetValue(k, static_cast<int32_t>(k));
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    SetFlag<HardEvent::S_V>(0);
    WaitFlag<HardEvent::S_V>(0);
    return true;
}

static __aicore__ inline void RmtPrefetchChunk(const DsaGatherRmtArgs *args, RmtChunkBuf &cb, uint64_t start,
                                               uint32_t elems)
{
    RmtCopyTensor(cb.topk, args->topkTokenPositions + start * 4, elems);
    RmtCopyTensor(cb.slots, args->residentSlots + start * 4, elems);
    RmtCopyTensor(cb.mask, args->missMask + start * 4, elems);
}

static inline __aicore__ uint64_t RmtChunkPrep(RmtUbCache &c, RmtChunkBuf &cb, uint32_t elems)
{
    const uint32_t alignLen = static_cast<uint32_t>(RmtRoundUp(elems, 64));
    Compares<int32_t, uint8_t>(c.cmpMask, cb.mask, 0, AscendC::CMPMODE::NE, alignLen);
    PipeBarrier<PIPE_V>();
    uint64_t cnt = 0;
    GatherMask(c.hitIdx, c.arange, c.cmpMask.ReinterpretCast<uint32_t>(), true, elems, {1, 1, 0, 0}, cnt);
    if (cnt != elems) {
        uint64_t cnt2 = 0;
        uint64_t cnt3 = 0;
        GatherMask(c.hitTopk, cb.topk, c.cmpMask.ReinterpretCast<uint32_t>(), true, elems, {1, 1, 0, 0}, cnt2);
        GatherMask(c.hitSlots, cb.slots, c.cmpMask.ReinterpretCast<uint32_t>(), true, elems, {1, 1, 0, 0}, cnt3);
    }
    SetFlag<HardEvent::V_S>(2);
    WaitFlag<HardEvent::V_S>(2);
    return cnt;
}

static inline __aicore__ bool RmtResolvePair(const DsaGatherRmtArgs *args, uint64_t pair,
                                             uint64_t kvRecBytes, uint32_t bsShift, uint32_t bsMask,
                                             RmtPairInfo &out)
{
    __gm__ int32_t *poolIdx = reinterpret_cast<__gm__ int32_t *>(args->requestPoolIndices);
    __gm__ int32_t *topkPos = reinterpret_cast<__gm__ int32_t *>(args->topkTokenPositions);
    __gm__ int32_t *resSlots = reinterpret_cast<__gm__ int32_t *>(args->residentSlots);
    __gm__ int32_t *mask = reinterpret_cast<__gm__ int32_t *>(args->missMask);
    __gm__ int32_t *hostTbl = reinterpret_cast<__gm__ int32_t *>(args->hostBlockTable);
    __gm__ int32_t *resTbl = reinterpret_cast<__gm__ int32_t *>(args->residentBlockTable);
    __gm__ int64_t *chIdxTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtChannelIdx);
    __gm__ int64_t *kvAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtKvAddr);

    if (mask[pair] == 0) {
        return false;
    }
    const uint32_t reqId = static_cast<uint32_t>(pair / args->queryCount);
    const int32_t poolEntry = poolIdx[reqId];
    if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= args->hostPoolCapacity) {
        return false;
    }
    const int32_t token = topkPos[pair];
    const int32_t slot = resSlots[pair];
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t srcLogical = static_cast<uint32_t>(token) >> bsShift;
    const uint32_t srcOff = static_cast<uint32_t>(token) & bsMask;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) >> bsShift;
    const uint32_t dstOff = static_cast<uint32_t>(slot) & bsMask;
    if (srcLogical >= args->hostTableWidth || dstLogical >= args->residentTableWidth) {
        return false;
    }
    const int32_t srcBlk = hostTbl[static_cast<uint64_t>(poolEntry) * args->hostTableWidth + srcLogical];
    const int32_t dstBlk = resTbl[static_cast<uint64_t>(reqId) * args->residentTableWidth + dstLogical];
    if (srcBlk < 0 || dstBlk < 0 || static_cast<uint32_t>(srcBlk) >= args->hostBlkNum ||
        static_cast<uint32_t>(dstBlk) >= args->residentBlkNum) {
        return false;
    }
    out.channelIdx = chIdxTbl[srcBlk];
    out.dstKvOff = ((static_cast<uint64_t>(dstBlk) << bsShift) + dstOff) * kvRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(kvAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * kvRecBytes);
    return true;
}

static inline __aicore__ bool RmtResolveHit(const DsaGatherRmtArgs *args, uint64_t pair, int32_t token,
                                            int32_t slot, RmtUbCache &c, uint64_t kvRecBytes, uint32_t bsShift,
                                            uint32_t bsMask, RmtPairCache &rc, RmtPairInfo &out)
{
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t reqId = static_cast<uint32_t>(pair / args->queryCount);
    if (reqId != rc.reqId) {
        rc.reqId = reqId;
        rc.poolEntry = -1;
        rc.srcLogical = 0xFFFFFFFFU;
        rc.dstLogical = 0xFFFFFFFFU;
    }
    const uint32_t srcLogical = static_cast<uint32_t>(token) >> bsShift;
    const uint32_t srcOff = static_cast<uint32_t>(token) & bsMask;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) >> bsShift;
    const uint32_t dstOff = static_cast<uint32_t>(slot) & bsMask;

    int32_t poolEntry = rc.poolEntry;
    if (poolEntry < 0) {
        poolEntry = c.poolIdx(static_cast<int32_t>(reqId));
        if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= args->hostPoolCapacity) {
            return false;
        }
        rc.poolEntry = poolEntry;
    }
    int64_t srcKvBase;
    int64_t chIdx;
    if (srcLogical == rc.srcLogical) {
        srcKvBase = rc.srcKvBase;
        chIdx = rc.chIdx;
    } else {
        if (srcLogical >= args->hostTableWidth) {
            return false;
        }
        const int32_t srcBlk = c.hostTbl(
            static_cast<int32_t>(static_cast<uint64_t>(poolEntry) * args->hostTableWidth + srcLogical));
        if (srcBlk < 0 || static_cast<uint32_t>(srcBlk) >= args->hostBlkNum) {
            return false;
        }
        srcKvBase = c.kvAddr(srcBlk);
        chIdx = c.chIdx(srcBlk);
        rc.srcLogical = srcLogical;
        rc.srcKvBase = srcKvBase;
        rc.chIdx = chIdx;
    }
    int32_t dstBlk;
    if (dstLogical == rc.dstLogical) {
        dstBlk = rc.dstBlk;
    } else {
        if (dstLogical >= args->residentTableWidth) {
            return false;
        }
        dstBlk = c.resTbl(
            static_cast<int32_t>(static_cast<uint64_t>(reqId) * args->residentTableWidth + dstLogical));
        if (dstBlk < 0 || static_cast<uint32_t>(dstBlk) >= args->residentBlkNum) {
            return false;
        }
        rc.dstLogical = dstLogical;
        rc.dstBlk = dstBlk;
    }
    out.channelIdx = chIdx;
    out.dstKvOff = ((static_cast<uint64_t>(dstBlk) << bsShift) + dstOff) * kvRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(srcKvBase + static_cast<int64_t>(srcOff) * kvRecBytes);
    return true;
}

template <typename BH>
static __aicore__ inline int32_t RmtAppendGate(asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> &ac, BH &bh,
                                               uint32_t &pending, uint32_t &committed, int32_t &stage)
{
    stage = 0;
    if (++pending != DSA_RMT_BATCH_WQEBB_LIMIT) {
        return asc::HCOMM_SUCCESS;
    }
    int32_t ret = ac.batch_commit(bh);
    if (ret != asc::HCOMM_SUCCESS) {
        stage = 1;
        return ret;
    }
    pending = 0;
    committed += DSA_RMT_BATCH_WQEBB_LIMIT;
    if (committed >= DSA_RMT_BATCH_DRAIN_LIMIT) {
        ret = ac.drain(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            stage = 2;
            return ret;
        }
        committed = 0;
    }
    return asc::HCOMM_SUCCESS;
}

template <typename BH>
static __aicore__ inline uint64_t RmtPostPair(asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> &ac, BH &bh,
                                              __gm__ uint8_t *resKvGm, const RmtPairInfo &rp, bool lastPair,
                                              uint64_t pair, uint64_t kvRecBytes, uint32_t &pending,
                                              uint32_t &committed, uint64_t &copied)
{
    const uint32_t channelIdx = static_cast<uint32_t>(rp.channelIdx);
    auto &kvRef = ac.get_handle_ref(bh, channelIdx, rp.srcKv);
    const bool cqe = (pending + 1 == DSA_RMT_BATCH_WQEBB_LIMIT) || lastPair;
    int32_t ret;
    if (cqe) {
        ret = ac.read_nbi<DSA_RMT_WQE_CQE>(kvRef, reinterpret_cast<GM_ADDR>(resKvGm + rp.dstKvOff), rp.srcKv,
                                           static_cast<uint32_t>(kvRecBytes));
    } else {
        ret = ac.read_nbi<DSA_RMT_WQE_NO_CQE>(kvRef, reinterpret_cast<GM_ADDR>(resKvGm + rp.dstKvOff), rp.srcKv,
                                              static_cast<uint32_t>(kvRecBytes));
    }
    if (ret != asc::HCOMM_SUCCESS) {
        return 0x200 + (pair & 0xFF) + (static_cast<uint64_t>(ret) << 16);
    }
    int32_t stage = 0;
    ret = RmtAppendGate(ac, bh, pending, committed, stage);
    if (ret != asc::HCOMM_SUCCESS) {
        return (stage == 2 ? 0x500 : 0x400) + (static_cast<uint64_t>(ret) & 0xFFFFFF);
    }
    copied++;
    return 0;
}

}

extern "C" __global__ __aicore__ void dsa_gather_rmt(
    uint64_t residentKv, uint64_t residentBlockTable, uint64_t hostBlockTable,
    uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots, uint64_t missMask,
    uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t statusGm,
    uint32_t numRequests, uint32_t queryCount, uint32_t blockSize, uint32_t kvDim, uint32_t kvElemSize,
    uint32_t hostPoolCapacity, uint32_t hostTableWidth, uint32_t residentTableWidth, uint32_t hostBlkNum,
    uint32_t residentBlkNum)
{
    DsaGatherRmtArgs argsStorage{};
    argsStorage.residentKv = residentKv;
    argsStorage.residentBlockTable = residentBlockTable;
    argsStorage.hostBlockTable = hostBlockTable;
    argsStorage.requestPoolIndices = requestPoolIndices;
    argsStorage.topkTokenPositions = topkTokenPositions;
    argsStorage.residentSlots = residentSlots;
    argsStorage.missMask = missMask;
    argsStorage.rmtMultiChannels = rmtMultiChannels;
    argsStorage.rmtChannelIdx = rmtChannelIdx;
    argsStorage.rmtKvAddr = rmtKvAddr;
    argsStorage.status = statusGm;
    argsStorage.numRequests = numRequests;
    argsStorage.queryCount = queryCount;
    argsStorage.blockSize = blockSize;
    argsStorage.kvDim = kvDim;
    argsStorage.kvElemSize = kvElemSize;
    argsStorage.hostPoolCapacity = hostPoolCapacity;
    argsStorage.hostTableWidth = hostTableWidth;
    argsStorage.residentTableWidth = residentTableWidth;
    argsStorage.hostBlkNum = hostBlkNum;
    argsStorage.residentBlkNum = residentBlkNum;
    const DsaGatherRmtArgs *args = &argsStorage;

    const uint32_t coreId = GetBlockIdx();
    DsaRmtStatusWriter w;
    DsaRmtStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);

    const uint64_t pairCount = static_cast<uint64_t>(args->numRequests) * args->queryCount;
    const uint32_t coreCount = GetBlockNum();
    const uint64_t pairsPerCore = pairCount / coreCount;
    const uint64_t tailCores = pairCount % coreCount;
    const uint64_t corePairCount = pairsPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t pairBegin = static_cast<uint64_t>(coreId) * pairsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t pairEnd = pairBegin + corePairCount;

    __gm__ uint8_t *resKvGm = reinterpret_cast<__gm__ uint8_t *>(args->residentKv);
    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->rmtMultiChannels);

    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    uint32_t bsShift = 0;
    while ((1ULL << bsShift) < static_cast<uint64_t>(args->blockSize)) {
        ++bsShift;
    }
    const uint32_t bsMask = args->blockSize - 1U;

    if (pairBegin >= pairEnd) {
        DsaRmtStatusSet(w, 1, 0);
        DsaRmtStatusFinish(w, 0);
        DsaRmtKernelEpilogue();
        return;
    }

    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[DSA_RMT_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, DSA_RMT_BATCH_BUF_SIZE);
    uint32_t pending = 0;
    uint32_t committed = 0;
    uint64_t copied = 0;

    RmtUbCache cache;
    if (RmtUbInit(w.pipe, cache, args)) {
        RmtPairCache rc;
        RmtChunkBuf *cur = &cache.a;
        RmtChunkBuf *nxt = &cache.b;
        uint32_t evtCur = 0;
        uint32_t evtNxt = 1;
        uint64_t cs = pairBegin & ~7ULL;
        const uint64_t endAligned = (pairEnd + 7ULL) & ~7ULL;
        const uint64_t firstEnd = (cs + DSA_RMT_CHUNK_PAIRS < endAligned) ? cs + DSA_RMT_CHUNK_PAIRS : endAligned;
        RmtPrefetchChunk(args, *cur, cs,
                         static_cast<uint32_t>(RmtRoundUp(firstEnd - cs, 8)));
        SetFlag<HardEvent::MTE2_V>(evtCur);
        while (cs < endAligned) {
            const uint64_t ce = (cs + DSA_RMT_CHUNK_PAIRS < endAligned) ? cs + DSA_RMT_CHUNK_PAIRS : endAligned;
            WaitFlag<HardEvent::MTE2_V>(evtCur);
            if (ce < endAligned) {
                const uint64_t nextEnd =
                    (ce + DSA_RMT_CHUNK_PAIRS < endAligned) ? ce + DSA_RMT_CHUNK_PAIRS : endAligned;
                RmtPrefetchChunk(args, *nxt, ce, static_cast<uint32_t>(RmtRoundUp(nextEnd - ce, 8)));
                SetFlag<HardEvent::MTE2_V>(evtNxt);
            }
            const uint64_t lo = (pairBegin > cs) ? pairBegin : cs;
            const uint64_t hi = (pairEnd < ce) ? pairEnd : ce;
            const uint32_t elems = static_cast<uint32_t>(RmtRoundUp(ce - cs, 8));
            const uint64_t cnt = RmtChunkPrep(cache, *cur, elems);
            uint64_t ecErr = 0;
            if (cnt == elems) {
                uint64_t pair = lo;
                while (ecErr == 0 && hi - pair >= 4) {
                    const int32_t i0 = static_cast<int32_t>(pair - cs);
                    RmtPairInfo rp0, rp1, rp2, rp3;
                    const bool ok0 = RmtResolveHit(args, pair + 0, cur->topk(i0 + 0), cur->slots(i0 + 0),
                                                   cache, kvRecBytes, bsShift, bsMask, rc, rp0);
                    const bool ok1 = RmtResolveHit(args, pair + 1, cur->topk(i0 + 1), cur->slots(i0 + 1),
                                                   cache, kvRecBytes, bsShift, bsMask, rc, rp1);
                    const bool ok2 = RmtResolveHit(args, pair + 2, cur->topk(i0 + 2), cur->slots(i0 + 2),
                                                   cache, kvRecBytes, bsShift, bsMask, rc, rp2);
                    const bool ok3 = RmtResolveHit(args, pair + 3, cur->topk(i0 + 3), cur->slots(i0 + 3),
                                                   cache, kvRecBytes, bsShift, bsMask, rc, rp3);
                    if (ok0) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp0, pair + 1 == hi, pair + 0,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    if (ok1) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp1, pair + 2 == hi, pair + 1,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    if (ok2) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp2, pair + 3 == hi, pair + 2,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    if (ok3) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp3, pair + 4 == hi, pair + 3,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    pair += 4;
                }
                while (ecErr == 0 && pair < hi) {
                    RmtPairInfo rp;
                    const int32_t i = static_cast<int32_t>(pair - cs);
                    if (RmtResolveHit(args, pair, cur->topk(i), cur->slots(i), cache, kvRecBytes, bsShift,
                                      bsMask, rc, rp)) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp, pair + 1 == hi, pair,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    ++pair;
                }
            } else {
                bool done = false;
                uint64_t k = 0;
                while (!done && ecErr == 0 && k + 4 <= cnt) {
                    const int32_t kk = static_cast<int32_t>(k);
                    const uint64_t pr0 = cs + static_cast<uint64_t>(cache.hitIdx(kk));
                    const uint64_t pr1 = cs + static_cast<uint64_t>(cache.hitIdx(kk + 1));
                    const uint64_t pr2 = cs + static_cast<uint64_t>(cache.hitIdx(kk + 2));
                    const uint64_t pr3 = cs + static_cast<uint64_t>(cache.hitIdx(kk + 3));
                    const bool act0 = (pr0 >= lo) && (pr0 < hi);
                    const bool act1 = (pr1 >= lo) && (pr1 < hi);
                    const bool act2 = (pr2 >= lo) && (pr2 < hi);
                    const bool act3 = (pr3 >= lo) && (pr3 < hi);
                    RmtPairInfo rp0, rp1, rp2, rp3;
                    bool ok0 = false, ok1 = false, ok2 = false, ok3 = false;
                    if (act0) {
                        ok0 = RmtResolveHit(args, pr0, cache.hitTopk(kk), cache.hitSlots(kk), cache,
                                            kvRecBytes, bsShift, bsMask, rc, rp0);
                    }
                    if (act1) {
                        ok1 = RmtResolveHit(args, pr1, cache.hitTopk(kk + 1), cache.hitSlots(kk + 1),
                                            cache, kvRecBytes, bsShift, bsMask, rc, rp1);
                    }
                    if (act2) {
                        ok2 = RmtResolveHit(args, pr2, cache.hitTopk(kk + 2), cache.hitSlots(kk + 2),
                                            cache, kvRecBytes, bsShift, bsMask, rc, rp2);
                    }
                    if (act3) {
                        ok3 = RmtResolveHit(args, pr3, cache.hitTopk(kk + 3), cache.hitSlots(kk + 3),
                                            cache, kvRecBytes, bsShift, bsMask, rc, rp3);
                    }
                    if (pr3 >= hi) {
                        done = true;
                    }
                    if (act0 && ok0) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp0, pr0 + 1 == hi, pr0,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    if (act1 && ok1) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp1, pr1 + 1 == hi, pr1,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    if (act2 && ok2) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp2, pr2 + 1 == hi, pr2,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    if (act3 && ok3) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp3, pr3 + 1 == hi, pr3,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    k += 4;
                }
                while (!done && ecErr == 0 && k < cnt) {
                    const int32_t kk = static_cast<int32_t>(k);
                    const uint64_t pair = cs + static_cast<uint64_t>(cache.hitIdx(kk));
                    if (pair < lo) {
                        ++k;
                        continue;
                    }
                    if (pair >= hi) {
                        break;
                    }
                    RmtPairInfo rp;
                    if (RmtResolveHit(args, pair, cache.hitTopk(kk), cache.hitSlots(kk), cache,
                                      kvRecBytes, bsShift, bsMask, rc, rp)) {
                        const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp, pair + 1 == hi, pair,
                                                        kvRecBytes, pending, committed, copied);
                        if (ec != 0) {
                            ecErr = ec;
                            break;
                        }
                    }
                    ++k;
                }
            }
            if (ecErr != 0) {
                DsaRmtStatusFinish(w, ecErr);
                DsaRmtKernelEpilogue();
                return;
            }
            cs = ce;
            RmtChunkBuf *t = cur;
            cur = nxt;
            nxt = t;
            const uint32_t te = evtCur;
            evtCur = evtNxt;
            evtNxt = te;
        }
    } else {
        for (uint64_t pair = pairBegin; pair < pairEnd; ++pair) {
            RmtPairInfo rp;
            if (!RmtResolvePair(args, pair, kvRecBytes, bsShift, bsMask, rp)) {
                continue;
            }
            const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, rp, pair + 1 == pairEnd, pair, kvRecBytes,
                                            pending, committed, copied);
            if (ec != 0) {
                DsaRmtStatusFinish(w, ec);
                DsaRmtKernelEpilogue();
                return;
            }
        }
    }
    if (pending > 0) {
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            DsaRmtKernelEpilogue();
            return;
        }
    }
    DsaRmtStatusSet(w, 1, copied);
    int32_t ret = asccomm.drain(bh);
    if (ret != asc::HCOMM_SUCCESS) {
        DsaRmtStatusFinish(w, 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
        DsaRmtKernelEpilogue();
        return;
    }
    DsaRmtStatusFinish(w, 0);
    DsaRmtKernelEpilogue();
}
