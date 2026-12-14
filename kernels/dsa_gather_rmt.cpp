/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_gather_rmt：批量回源读。按 miss_mask 逐记录从远端内存池读取 per-token 的
 * KV/RoPE 向量，直写本端 resident 物理块池（URMA GM 直写，无 UB staging、无 host 中转）。
 *
 * 寻址：源 = pool_entry 两跳（batch 行 → 稳定池行 → 源物理块），目标 = slot 一跳
 * （batch 行 → 目标物理块）。合法性三层校验（索引非负 / 逻辑块不越表宽 / 物理块不越池）
 * 加 miss_mask 唯一闸门，全部在 AIV 上完成：非法或未 miss 的 pair 零搬运、不报错。
 * 搬运：asc::asccomm<UB_CTP> 批量 read_nbi（单 SGE WQE = 1 WQEBB，批量缓冲满 32 条
 * batch_commit，在途达 512 条界护 Drain，收尾一次 Drain）。kv 与 rope 共用同一 handle
 * （单流提交，CQE 顺序自洽）。
 * 解析加速：小表（池索引/两级页表/路由表）整表常驻 UB，大表（topk/slots/mask）
 * 分块双缓冲预取（MTE2 搬入与解析重叠）；表基址非 32B 对齐或总量超 UB 预算
 * （192KB）时回退 GM 直读。
 * 多核：pair（req_id × query_id）按核均分（尾核 +1），核间零依赖；每核一条
 * multi_channel_handle（独立 Jetty/SQ，核间提交物理隔离），核内按源物理块所在段
 * get_handle_ref(channelIdx) 路由。表入参可靠性（rmtMultiChannels 长度 = blockDim、
 * rmtChannelIdx ∈ [0, 段数)）由 host 层校验保证；越界由 impl get_handle_ref 的
 * channel_idx >= channel_num 硬检查兜底。
 * 错误码：0x2xx=kv 追加（[16:24]=通信库返回码）、0x3xx=rope 追加、0x4xx=batch_commit、
 *        0x5xx=drain（[16:24]=通信库返回码）。状态页协议见 common/dsa_rmt_types.h。
 */

#include "kernel_common.h"

namespace {

constexpr uint32_t DSA_RMT_BATCH_BUF_SIZE = 2048; // WQE 准备缓冲（字节），须小于 SQ 容量（impl 默认
                                                  // jetty sqDepth=8192，WQEBB 口径更宽）；32B 对齐
constexpr uint32_t DSA_RMT_BATCH_WQEBB_LIMIT = DSA_RMT_BATCH_BUF_SIZE / 64; // 单批提交 WQEBB 上限；
                                                  // 单 SGE 批量 WQE 恰 1 WQEBB，追加计数达限即 commit
constexpr uint32_t DSA_RMT_BATCH_DRAIN_LIMIT = 512; // 已提交未 Drain 的在途 WQEBB 阈值（触发即
                                                  // Drain，在途上限 512+32）。impl 契约"多批 commit
                                                  // 后一次 Drain 由调用方保证 SQ/CQ 不溢出"——
                                                  // BatchCommit 只查单批 < sqDepth 不查累积在途；
                                                  // 界住单核极端集中分布，正常分档永不触发

constexpr uint32_t DSA_RMT_CHUNK_PAIRS = 1024;         // 大表分块粒度（pair 数）
constexpr uint32_t DSA_RMT_UB_TABLE_BUDGET = 192 * 1024; // 表缓存 UB 预算（字节）

// CQE 策略：批末条（闸门计数达限）与全局末对末条带 cqe=1 作为完成哨兵，
// 其余 cqe=0（单流保序下哨兵落地即全批完成，drain 依累计 CQE 追踪）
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

// pair 解析结果：校验通过且 miss 时填充，调用方据此追加批量读
struct RmtPairInfo {
    int64_t channelIdx;    // 源块所在段号（rmtChannelIdx[srcBlk]，get_handle_ref 的 channel_idx）
    uint64_t dstKvOff;     // resident KV 池内目标偏移（字节）
    uint64_t dstRopeOff;   // resident RoPE 池内目标偏移（字节）
    GM_ADDR srcKv;         // 远端 kv 区源地址
    GM_ADDR srcRope;       // 远端 rope 区源地址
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
    TBuf<TPosition::VECIN> bRope;
    LocalTensor<int32_t> poolIdx;
    LocalTensor<int32_t> resTbl;
    LocalTensor<int32_t> hostTbl;
    LocalTensor<int64_t> chIdx;
    LocalTensor<int64_t> kvAddr;
    LocalTensor<int64_t> ropeAddr;
    RmtChunkBuf a;
    RmtChunkBuf b;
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
    const uint64_t bases[9] = {args->requestPoolIndices, args->residentBlockTable, args->hostBlockTable,
                               args->rmtChannelIdx, args->rmtKvAddr, args->rmtRopeAddr,
                               args->topkTokenPositions, args->residentSlots, args->missMask};
    for (uint32_t k = 0; k < 9; k++) {
        if (bases[k] & 31ULL) {
            return false;
        }
    }
    const uint64_t poolElems = RmtRoundUp(args->numRequests, 8);
    const uint64_t resElems = RmtRoundUp(static_cast<uint64_t>(args->numRequests) * args->residentTableWidth, 8);
    const uint64_t hostElems = RmtRoundUp(static_cast<uint64_t>(args->hostPoolCapacity) * args->hostTableWidth, 8);
    const uint64_t blkElems = RmtRoundUp(args->hostBlkNum, 4);
    const uint64_t chunkElems = RmtRoundUp(DSA_RMT_CHUNK_PAIRS, 8);
    const uint64_t total = (poolElems + resElems + hostElems) * 4 + blkElems * 8 * 3 + chunkElems * 4 * 3 * 2;
    if (poolElems == 0 || resElems == 0 || hostElems == 0 || blkElems == 0 || total > DSA_RMT_UB_TABLE_BUDGET) {
        return false;
    }
    pipe.InitBuffer(c.bPool, static_cast<uint32_t>(poolElems * 4));
    pipe.InitBuffer(c.bRes, static_cast<uint32_t>(resElems * 4));
    pipe.InitBuffer(c.bHost, static_cast<uint32_t>(hostElems * 4));
    pipe.InitBuffer(c.bCh, static_cast<uint32_t>(blkElems * 8));
    pipe.InitBuffer(c.bKv, static_cast<uint32_t>(blkElems * 8));
    pipe.InitBuffer(c.bRope, static_cast<uint32_t>(blkElems * 8));
    pipe.InitBuffer(c.a.bTopk, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.a.bSlots, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.a.bMask, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.b.bTopk, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.b.bSlots, static_cast<uint32_t>(chunkElems * 4));
    pipe.InitBuffer(c.b.bMask, static_cast<uint32_t>(chunkElems * 4));
    c.poolIdx = c.bPool.Get<int32_t>();
    c.resTbl = c.bRes.Get<int32_t>();
    c.hostTbl = c.bHost.Get<int32_t>();
    c.chIdx = c.bCh.Get<int64_t>();
    c.kvAddr = c.bKv.Get<int64_t>();
    c.ropeAddr = c.bRope.Get<int64_t>();
    c.a.topk = c.a.bTopk.Get<int32_t>();
    c.a.slots = c.a.bSlots.Get<int32_t>();
    c.a.mask = c.a.bMask.Get<int32_t>();
    c.b.topk = c.b.bTopk.Get<int32_t>();
    c.b.slots = c.b.bSlots.Get<int32_t>();
    c.b.mask = c.b.bMask.Get<int32_t>();
    RmtCopyTensor(c.poolIdx, args->requestPoolIndices, static_cast<uint32_t>(poolElems));
    RmtCopyTensor(c.resTbl, args->residentBlockTable, static_cast<uint32_t>(resElems));
    RmtCopyTensor(c.hostTbl, args->hostBlockTable, static_cast<uint32_t>(hostElems));
    RmtCopyTensor(c.chIdx, args->rmtChannelIdx, static_cast<uint32_t>(blkElems));
    RmtCopyTensor(c.kvAddr, args->rmtKvAddr, static_cast<uint32_t>(blkElems));
    RmtCopyTensor(c.ropeAddr, args->rmtRopeAddr, static_cast<uint32_t>(blkElems));
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    return true;
}

static __aicore__ inline void RmtPrefetchChunk(const DsaGatherRmtArgs *args, RmtChunkBuf &cb, uint64_t start,
                                               uint32_t elems)
{
    RmtCopyTensor(cb.topk, args->topkTokenPositions + start * 4, elems);
    RmtCopyTensor(cb.slots, args->residentSlots + start * 4, elems);
    RmtCopyTensor(cb.mask, args->missMask + start * 4, elems);
}

// 三层校验 + miss 闸门；返回 false 表示本 pair 不搬运。
// reqId 由 pair 除取（AIV 无硬件除法，软件除相对 RDMA 搬运可忽略）。
static inline __aicore__ bool RmtResolvePair(const DsaGatherRmtArgs *args, uint64_t pair, RmtPairInfo &out)
{
    __gm__ int32_t *poolIdx = reinterpret_cast<__gm__ int32_t *>(args->requestPoolIndices);
    __gm__ int32_t *topkPos = reinterpret_cast<__gm__ int32_t *>(args->topkTokenPositions);
    __gm__ int32_t *resSlots = reinterpret_cast<__gm__ int32_t *>(args->residentSlots);
    __gm__ int32_t *mask = reinterpret_cast<__gm__ int32_t *>(args->missMask);
    __gm__ int32_t *hostTbl = reinterpret_cast<__gm__ int32_t *>(args->hostBlockTable);
    __gm__ int32_t *resTbl = reinterpret_cast<__gm__ int32_t *>(args->residentBlockTable);
    __gm__ int64_t *chIdxTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtChannelIdx);
    __gm__ int64_t *kvAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtKvAddr);
    __gm__ int64_t *ropeAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtRopeAddr);

    const uint32_t reqId = static_cast<uint32_t>(pair / args->queryCount);
    const int32_t poolEntry = poolIdx[reqId];
    if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= args->hostPoolCapacity || mask[pair] == 0) {
        return false;
    }
    const int32_t token = topkPos[pair];
    const int32_t slot = resSlots[pair];
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t bs = args->blockSize;
    const uint32_t srcLogical = static_cast<uint32_t>(token) / bs;
    const uint32_t srcOff = static_cast<uint32_t>(token) % bs;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) / bs;
    const uint32_t dstOff = static_cast<uint32_t>(slot) % bs;
    if (srcLogical >= args->hostTableWidth || dstLogical >= args->residentTableWidth) {
        return false;
    }
    const int32_t srcBlk = hostTbl[static_cast<uint64_t>(poolEntry) * args->hostTableWidth + srcLogical];
    const int32_t dstBlk = resTbl[static_cast<uint64_t>(reqId) * args->residentTableWidth + dstLogical];
    if (srcBlk < 0 || dstBlk < 0 || static_cast<uint32_t>(srcBlk) >= args->hostBlkNum ||
        static_cast<uint32_t>(dstBlk) >= args->residentBlkNum) {
        return false;
    }
    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t ropeRecBytes = static_cast<uint64_t>(args->ropeDim) * args->ropeElemSize;
    out.channelIdx = chIdxTbl[srcBlk];  // 值域由 host 校验保证（[0, 段数)），impl 兜底硬检查
    out.dstKvOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * kvRecBytes;
    out.dstRopeOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * ropeRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(kvAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * kvRecBytes);
    out.srcRope = reinterpret_cast<GM_ADDR>(ropeAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * ropeRecBytes);
    return true;
}

static inline __aicore__ bool RmtResolvePairUb(const DsaGatherRmtArgs *args, uint64_t pair, uint64_t chunkStart,
                                               RmtUbCache &c, RmtChunkBuf &cb, RmtPairInfo &out)
{
    const uint32_t reqId = static_cast<uint32_t>(pair / args->queryCount);
    const int32_t i = static_cast<int32_t>(pair - chunkStart);
    const int32_t poolEntry = c.poolIdx(static_cast<int32_t>(reqId));
    if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= args->hostPoolCapacity || cb.mask(i) == 0) {
        return false;
    }
    const int32_t token = cb.topk(i);
    const int32_t slot = cb.slots(i);
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t bs = args->blockSize;
    const uint32_t srcLogical = static_cast<uint32_t>(token) / bs;
    const uint32_t srcOff = static_cast<uint32_t>(token) % bs;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) / bs;
    const uint32_t dstOff = static_cast<uint32_t>(slot) % bs;
    if (srcLogical >= args->hostTableWidth || dstLogical >= args->residentTableWidth) {
        return false;
    }
    const int32_t srcBlk = c.hostTbl(
        static_cast<int32_t>(static_cast<uint64_t>(poolEntry) * args->hostTableWidth + srcLogical));
    const int32_t dstBlk = c.resTbl(
        static_cast<int32_t>(static_cast<uint64_t>(reqId) * args->residentTableWidth + dstLogical));
    if (srcBlk < 0 || dstBlk < 0 || static_cast<uint32_t>(srcBlk) >= args->hostBlkNum ||
        static_cast<uint32_t>(dstBlk) >= args->residentBlkNum) {
        return false;
    }
    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t ropeRecBytes = static_cast<uint64_t>(args->ropeDim) * args->ropeElemSize;
    out.channelIdx = c.chIdx(srcBlk);
    out.dstKvOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * kvRecBytes;
    out.dstRopeOff = (static_cast<uint64_t>(dstBlk) * bs + dstOff) * ropeRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(c.kvAddr(srcBlk) + static_cast<int64_t>(srcOff) * kvRecBytes);
    out.srcRope = reinterpret_cast<GM_ADDR>(c.ropeAddr(srcBlk) + static_cast<int64_t>(srcOff) * ropeRecBytes);
    return true;
}

// 追加闸门：每 WQEBB 计 1（kv/rope 各自追加后各调一次），达 32 提交、在途达 512 Drain。
// 返回 0 成功；非 0 为通信库返回码，stage=1 提交失败 / 2 Drain 失败（调用方据此分段编码错误码）。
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
    if (committed >= DSA_RMT_BATCH_DRAIN_LIMIT) {  // 在途界护（此时 preSqCnt==0，满足 Drain 前置）
        ret = ac.drain(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            stage = 2;
            return ret;
        }
        committed = 0;
    }
    return asc::HCOMM_SUCCESS;
}

// 单 pair 发射（kv + rope 两条读 + 追加闸门）；返回 0 成功，非 0 为错误码。
template <typename BH>
static __aicore__ inline uint64_t RmtPostPair(asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> &ac, BH &bh,
                                              __gm__ uint8_t *resKvGm, __gm__ uint8_t *resRopeGm,
                                              const RmtPairInfo &rp, bool lastPair, uint64_t pair,
                                              uint64_t kvRecBytes, uint64_t ropeRecBytes, uint32_t &pending,
                                              uint32_t &committed, uint64_t &copied)
{
    const uint32_t channelIdx = static_cast<uint32_t>(rp.channelIdx);
    auto &kvRef = ac.get_handle_ref(bh, channelIdx, rp.srcKv);
    const bool kvCqe = (pending + 1 == DSA_RMT_BATCH_WQEBB_LIMIT) || (lastPair && ropeRecBytes == 0);
    int32_t ret;
    if (kvCqe) {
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
    if (ropeRecBytes > 0) {  // rope 与 kv 同流同 handle（单流提交，无分相）
        auto &ropeRef = ac.get_handle_ref(bh, channelIdx, rp.srcRope);
        const bool ropeCqe = (pending + 1 == DSA_RMT_BATCH_WQEBB_LIMIT) || lastPair;
        if (ropeCqe) {
            ret = ac.read_nbi<DSA_RMT_WQE_CQE>(ropeRef, reinterpret_cast<GM_ADDR>(resRopeGm + rp.dstRopeOff),
                                               rp.srcRope, static_cast<uint32_t>(ropeRecBytes));
        } else {
            ret = ac.read_nbi<DSA_RMT_WQE_NO_CQE>(ropeRef, reinterpret_cast<GM_ADDR>(resRopeGm + rp.dstRopeOff),
                                                  rp.srcRope, static_cast<uint32_t>(ropeRecBytes));
        }
        if (ret != asc::HCOMM_SUCCESS) {
            return 0x300 + (pair & 0xFF) + (static_cast<uint64_t>(ret) << 16);
        }
        ret = RmtAppendGate(ac, bh, pending, committed, stage);
        if (ret != asc::HCOMM_SUCCESS) {
            return (stage == 2 ? 0x500 : 0x400) + (static_cast<uint64_t>(ret) & 0xFFFFFF);
        }
    }
    copied++;
    return 0;
}

}  // namespace

// fatbin 纯设备编译（ascendc_fatbin_library）无 auto-gen 包装：host 层将参数结构体按字节
// memcpy 进参数块后 aclrtLaunchKernelWithHostArgs 下发，内核实参即参数块本身（不是指向
// 参数块的 GM 指针）。故入口签名与 DsaGatherRmtArgs 字段顺序/类型严格一致（尾置 reserved
// 不参与签名），体内重组为结构体后使用。
extern "C" __global__ __aicore__ void dsa_gather_rmt(
    uint64_t residentKv, uint64_t residentRope, uint64_t residentBlockTable, uint64_t hostBlockTable,
    uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots, uint64_t missMask,
    uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t rmtRopeAddr,
    uint64_t statusGm, uint32_t numRequests, uint32_t queryCount, uint32_t blockSize, uint32_t kvDim,
    uint32_t ropeDim, uint32_t kvElemSize, uint32_t ropeElemSize, uint32_t hostPoolCapacity,
    uint32_t hostTableWidth, uint32_t residentTableWidth, uint32_t hostBlkNum, uint32_t residentBlkNum)
{
    DsaGatherRmtArgs argsStorage{};
    argsStorage.residentKv = residentKv;
    argsStorage.residentRope = residentRope;
    argsStorage.residentBlockTable = residentBlockTable;
    argsStorage.hostBlockTable = hostBlockTable;
    argsStorage.requestPoolIndices = requestPoolIndices;
    argsStorage.topkTokenPositions = topkTokenPositions;
    argsStorage.residentSlots = residentSlots;
    argsStorage.missMask = missMask;
    argsStorage.rmtMultiChannels = rmtMultiChannels;
    argsStorage.rmtChannelIdx = rmtChannelIdx;
    argsStorage.rmtKvAddr = rmtKvAddr;
    argsStorage.rmtRopeAddr = rmtRopeAddr;
    argsStorage.status = statusGm;
    argsStorage.numRequests = numRequests;
    argsStorage.queryCount = queryCount;
    argsStorage.blockSize = blockSize;
    argsStorage.kvDim = kvDim;
    argsStorage.ropeDim = ropeDim;
    argsStorage.kvElemSize = kvElemSize;
    argsStorage.ropeElemSize = ropeElemSize;
    argsStorage.hostPoolCapacity = hostPoolCapacity;
    argsStorage.hostTableWidth = hostTableWidth;
    argsStorage.residentTableWidth = residentTableWidth;
    argsStorage.hostBlkNum = hostBlkNum;
    argsStorage.residentBlkNum = residentBlkNum;
    const DsaGatherRmtArgs *args = &argsStorage;

    const uint32_t coreId = GetBlockIdx();
    DsaRmtStatusWriter w;
    DsaRmtStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);  // 每核独立槽

    const uint64_t pairCount = static_cast<uint64_t>(args->numRequests) * args->queryCount;
    const uint32_t coreCount = GetBlockNum();
    const uint64_t pairsPerCore = pairCount / coreCount;
    const uint64_t tailCores = pairCount % coreCount;
    const uint64_t corePairCount = pairsPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t pairBegin = static_cast<uint64_t>(coreId) * pairsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t pairEnd = pairBegin + corePairCount;

    __gm__ uint8_t *resKvGm = reinterpret_cast<__gm__ uint8_t *>(args->residentKv);
    __gm__ uint8_t *resRopeGm = reinterpret_cast<__gm__ uint8_t *>(args->residentRope);
    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->rmtMultiChannels);

    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t ropeRecBytes = static_cast<uint64_t>(args->ropeDim) * args->ropeElemSize;

    if (pairBegin >= pairEnd) {  // 无任务：不触碰句柄直接成功收尾（空批 make_batch_handle 无意义）
        DsaRmtStatusSet(w, 1, 0);
        DsaRmtStatusFinish(w, 0);
        DsaRmtKernelEpilogue();
        return;
    }

    // 每核一条 multi_channel_handle（独立 Jetty/SQ）；get_handle_ref 的 channel_idx =
    // 源块所在段号。批量接口无需 asccomm_init。
    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[DSA_RMT_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, DSA_RMT_BATCH_BUF_SIZE);
    uint32_t pending = 0;    // UB 准备缓冲内未提交的 WQEBB（每 read_nbi 追加 1 WQEBB：kv/rope 各计）
    uint32_t committed = 0;  // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain，防 SQ/CQ 溢出）
    uint64_t copied = 0;

    RmtUbCache cache;
    if (RmtUbInit(w.pipe, cache, args)) {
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
            for (uint64_t pair = lo; pair < hi; ++pair) {
                RmtPairInfo rp;
                if (!RmtResolvePairUb(args, pair, cs, cache, *cur, rp)) {
                    continue;
                }
                const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, resRopeGm, rp, pair + 1 == hi, pair,
                                                kvRecBytes, ropeRecBytes, pending, committed, copied);
                if (ec != 0) {
                    DsaRmtStatusFinish(w, ec);
                    DsaRmtKernelEpilogue();
                    return;
                }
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
            if (!RmtResolvePair(args, pair, rp)) {
                continue;
            }
            const uint64_t ec = RmtPostPair(asccomm, bh, resKvGm, resRopeGm, rp, pair + 1 == pairEnd, pair,
                                            kvRecBytes, ropeRecBytes, pending, committed, copied);
            if (ec != 0) {
                DsaRmtStatusFinish(w, ec);
                DsaRmtKernelEpilogue();
                return;
            }
        }
    }
    if (pending > 0) {  // 末批提交（Drain 要求 preSqCnt==0）
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            DsaRmtKernelEpilogue();
            return;
        }
    }
    DsaRmtStatusSet(w, 1, copied);  // word1 = 本核搬运 record 数
    int32_t ret = asccomm.drain(bh);  // 单 handle 单次收尾 Drain（kv/rope 同流，CQE 顺序自洽）
    if (ret != asc::HCOMM_SUCCESS) {
        DsaRmtStatusFinish(w, 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
        DsaRmtKernelEpilogue();
        return;
    }
    DsaRmtStatusFinish(w, 0);
    DsaRmtKernelEpilogue();
}
