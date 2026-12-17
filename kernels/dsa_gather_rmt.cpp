/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_gather_rmt：批量回源读。按 miss_mask 逐记录从远端内存池读取 per-token
 * 记录（kv‖rope 拼接单条），直写本端 resident 物理块池（URMA GM 直写，无 UB
 * staging、无 host 中转）。
 *
 * 寻址：源 = pool_entry 两跳（batch 行 → 稳定池行 → 源物理块），目标 = slot 一跳
 * （batch 行 → 目标物理块）。合法性三层校验（索引非负 / 逻辑块不越表宽 / 物理块不越池）
 * 加 miss_mask 唯一闸门，全部在 AIV 上完成：非法或未 miss 的 pair 零搬运、不报错。
 * 解析热路径：miss 闸门前置（非命中 pair 一次读即出局、零除法）；reqId 命中
 * 路径单次软除（实测优于增量游标：游标寄存器代价 ~26ns/miss 高于软除 ~20ns，
 * 故不引入游标）；blockSize 移位几何（2 的幂，host 层校验保证）；块级解析微
 * 缓存（源 (reqId,srcLogical)→{基址,段号}、请求级 poolEntry、目标 dstLogical
 * →dstBlk，命中免五表串行读链，请求切换三键同失）；chunk 稀疏分级（向量
 * Compare+GatherMask 预扫计数并紧凑{下标,topk,slots}，全命中 chunk 直通免逐
 * pair mask 读、部分命中只迭代命中项——零路径标量开销向量化摊零，仅 UB 路径）；
 * ② 4 路批量展开（同序先解析后投递：后继 pair 的 UB 读延迟与前驱解析/投递
 * 时序互叠，解析调用序不变故微缓存演化不变；投递错误出循环统一回写——错误
 * 后仅延迟 finish、无任何后续副作用）。
 * 搬运：asc::asccomm<UB_CTP> 批量 read_nbi（单记录单 SGE WQE = 1 WQEBB，批量缓冲满
 * 32 条 batch_commit，在途达 512 条界护 Drain，收尾一次 Drain）。单记录单流提交，
 * CQE 顺序自洽。
 * 多核：pair（req_id × query_id）按核均分（尾核 +1），核间零依赖；每核一条
 * multi_channel_handle（独立 Jetty/SQ，核间提交物理隔离），核内按源物理块所在段
 * get_handle_ref(channelIdx) 路由。表入参可靠性（rmtMultiChannels 长度 = blockDim、
 * rmtChannelIdx ∈ [0, 段数)）由 host 层校验保证；越界由 impl get_handle_ref 的
 * channel_idx >= channel_num 硬检查兜底。
 * 错误码：0x2xx=kv 追加（[16:24]=通信库返回码）、0x4xx=batch_commit、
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
    uint64_t dstKvOff;     // resident KV 池内目标偏移（字节，记录 = kv‖rope 拼接）
    GM_ADDR srcKv;         // 远端 kv 区源地址（rope 融入）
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
    // ③ 稀疏分级（VECCALC：向量写、标量读，V_S 同步交接）
    TBuf<TPosition::VECCALC> bArange;     // 常量 0..chunkElems-1（init 一次，GatherMask 下标源）
    TBuf<TPosition::VECCALC> bCmp;        // 压缩位图（每 lane 1bit，chunkElems/8 字节）
    TBuf<TPosition::VECCALC> bIdx;        // 紧凑原始下标（GatherMask 保序）
    TBuf<TPosition::VECCALC> bCTopk;      // 紧凑 topk
    TBuf<TPosition::VECCALC> bCSlots;     // 紧凑 slots
    LocalTensor<int32_t> arange;
    LocalTensor<uint8_t> cmpMask;
    LocalTensor<int32_t> compactIdx;
    LocalTensor<int32_t> compactTopk;
    LocalTensor<int32_t> compactSlots;
};

// 块级解析微缓存（寄存器级）：源侧 (reqId,srcLogical)→{源块基址,段号}、请求级
// poolEntry、目标侧 (reqId,dstLogical)→dstBlk。命中时跳过 poolIdx→hostTbl→chIdx/
// kvAddr/resTbl 串行 UB 读链（topk 块聚簇时 ~127/128 命中；均匀步长 31/32）。键
// 失配才走原三级校验并回填。语义透明：缓存值均为回填时已通过校验的表事实（表
// kernel 期间只读，与 UB 表缓存同一不可变假设），失败 pair 不回填、逐 pair 重走
// 原校验；请求切换时三键连同 poolEntry 同失，杜绝跨请求脏命中。键哨兵
// 0xFFFFFFFF/-1 不可达：UB 路径受 192KB 预算约束，numRequests/两表宽 ≤ 48K。
struct RmtResolveCache {
    uint32_t reqId = 0xFFFFFFFFU;       // 共享请求键
    int32_t poolEntry = -1;             // 池行（reqId 键匹配时有效，-1=未填）
    uint32_t srcLogical = 0xFFFFFFFFU;  // 源逻辑块键
    int64_t srcKvBase = 0;              // kvAddr[srcBlk]：源物理块基址
    int64_t chIdx = -1;                 // chIdx[srcBlk]：源块所在段号
    uint32_t dstLogical = 0xFFFFFFFFU;  // 目标逻辑块键
    int32_t dstBlk = -1;                // resTbl 行内目标物理块号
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
    const uint64_t cmpBytes = RmtRoundUp(chunkElems / 8, 32);  // ③ 位图 + 对齐余量
    const uint64_t total = (poolElems + resElems + hostElems) * 4 + blkElems * 8 * 2 + chunkElems * 4 * 3 * 2 +
                           chunkElems * 4 * 4 + cmpBytes;  // ③ 追加 arange+三紧凑流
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
    c.compactIdx = c.bIdx.Get<int32_t>();
    c.compactTopk = c.bCTopk.Get<int32_t>();
    c.compactSlots = c.bCSlots.Get<int32_t>();
    RmtCopyTensor(c.poolIdx, args->requestPoolIndices, static_cast<uint32_t>(poolElems));
    RmtCopyTensor(c.resTbl, args->residentBlockTable, static_cast<uint32_t>(resElems));
    RmtCopyTensor(c.hostTbl, args->hostBlockTable, static_cast<uint32_t>(hostElems));
    RmtCopyTensor(c.chIdx, args->rmtChannelIdx, static_cast<uint32_t>(blkElems));
    RmtCopyTensor(c.kvAddr, args->rmtKvAddr, static_cast<uint32_t>(blkElems));
    for (uint32_t k = 0; k < chunkElems; k++) {  // ③ 常量下标源（一次构建）
        c.arange.SetValue(k, static_cast<int32_t>(k));
    }
    SetFlag<HardEvent::MTE2_V>(0);
    WaitFlag<HardEvent::MTE2_V>(0);
    SetFlag<HardEvent::S_V>(0);  // ③ 标量写 arange → 向量读可见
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

// ③ chunk 稀疏分级预扫：mask 向量比较成压缩位图，GatherMask 保序紧凑原始下标
// 并回带计数；部分命中再紧凑 topk/slots（全命中 chunk 直通路径不用，不填）。
// 返回 chunk 内命中数。Compares 长度按 int32 向量重复拍 64 对齐（[elems,alignLen)
// 尾部为预取未覆盖的 UB 残值，位图可能非零但 GatherMask len=elems 不取）；位图/
// 紧凑流 VECCALC 向量写，V_S 同步后标量读（事件 2 专用于此，MTE2_V 0/1 归分块
// 双缓冲）。API 形制对齐 bsa_select_block_mask 同族先例（Compares/GatherMask/
// PipeBarrier/V_S）。elems 必须与本 chunk 预取长度一致（RoundUp(ce-cs,8)）。
// pattern 视图宽须等于 data 元素宽（CANN 9.3 硬约束：int32 data 配 uint32 pattern，
// 同一 packed 位图的更宽视图；fp16 data 才配 uint16——bsa 先例即此）。
static inline __aicore__ uint64_t RmtCompactChunk(RmtUbCache &c, RmtChunkBuf &cb, uint32_t elems)
{
    const uint32_t alignLen = static_cast<uint32_t>(RmtRoundUp(elems, 64));
    Compares<int32_t, uint8_t>(c.cmpMask, cb.mask, 0, AscendC::CMPMODE::NE, alignLen);
    PipeBarrier<PIPE_V>();
    uint64_t cnt = 0;
    GatherMask(c.compactIdx, c.arange, c.cmpMask.ReinterpretCast<uint32_t>(), true, elems, {1, 1, 0, 0}, cnt);
    if (cnt != elems) {
        uint64_t cnt2 = 0;
        uint64_t cnt3 = 0;
        GatherMask(c.compactTopk, cb.topk, c.cmpMask.ReinterpretCast<uint32_t>(), true, elems, {1, 1, 0, 0}, cnt2);
        GatherMask(c.compactSlots, cb.slots, c.cmpMask.ReinterpretCast<uint32_t>(), true, elems, {1, 1, 0, 0}, cnt3);
    }
    SetFlag<HardEvent::V_S>(2);
    WaitFlag<HardEvent::V_S>(2);
    return cnt;
}

// 三层校验 + miss 闸门；返回 false 表示本 pair 不搬运。
// miss 闸门前置：非命中 pair 一次读即出局（零除法）；reqId 命中路径单次软除
// （增量游标实测不抵寄存器代价，不引入）；kvRecBytes/bs 几何外提传入
// （blockSize 为 2 的幂，host 层校验保证，div/mod 换移位/与）。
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

    if (mask[pair] == 0) {  // miss 闸门前置：非命中 pair 零表访问、零除法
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
    out.channelIdx = chIdxTbl[srcBlk];  // 值域由 host 校验保证（[0, 段数)），impl 兜底硬检查
    out.dstKvOff = ((static_cast<uint64_t>(dstBlk) << bsShift) + dstOff) * kvRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(kvAddrTbl[srcBlk] + static_cast<int64_t>(srcOff) * kvRecBytes);
    return true;
}

// ③ 命中项解析共享体：miss 闸门在入口侧完成（直通分支=向量计数证明全命中、
// 紧凑分支=GatherMask 按位图选出恒命中），故体内无 mask 读；token/slot 负值
// 校验、三级校验、块级微缓存语义与逐 pair 直排版完全一致。
static inline __aicore__ bool RmtResolveHit(const DsaGatherRmtArgs *args, uint64_t pair, int32_t token,
                                            int32_t slot, RmtUbCache &c, uint64_t kvRecBytes, uint32_t bsShift,
                                            uint32_t bsMask, RmtResolveCache &rc, RmtPairInfo &out)
{
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t reqId = static_cast<uint32_t>(pair / args->queryCount);  // 仅命中 pair 付一次软除
    if (reqId != rc.reqId) {  // 请求切换：三键连同 poolEntry 同失（防跨请求脏命中）
        rc.reqId = reqId;
        rc.poolEntry = -1;
        rc.srcLogical = 0xFFFFFFFFU;
        rc.dstLogical = 0xFFFFFFFFU;
    }
    const uint32_t srcLogical = static_cast<uint32_t>(token) >> bsShift;
    const uint32_t srcOff = static_cast<uint32_t>(token) & bsMask;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) >> bsShift;
    const uint32_t dstOff = static_cast<uint32_t>(slot) & bsMask;

    int32_t poolEntry = rc.poolEntry;  // 请求级池行：同请求只读一次 poolIdx
    if (poolEntry < 0) {
        poolEntry = c.poolIdx(static_cast<int32_t>(reqId));
        if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= args->hostPoolCapacity) {
            return false;
        }
        rc.poolEntry = poolEntry;
    }
    int64_t srcKvBase;
    int64_t chIdx;
    if (srcLogical == rc.srcLogical) {  // 源块命中：hostTbl/chIdx/kvAddr 三读全免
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
    if (dstLogical == rc.dstLogical) {  // 目标块命中：resTbl 读免除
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
    out.channelIdx = chIdx;  // 值域由 host 校验保证（[0, 段数)），impl 兜底硬检查
    out.dstKvOff = ((static_cast<uint64_t>(dstBlk) << bsShift) + dstOff) * kvRecBytes;
    out.srcKv = reinterpret_cast<GM_ADDR>(srcKvBase + static_cast<int64_t>(srcOff) * kvRecBytes);
    return true;
}

// 追加闸门：每 WQEBB 计 1（每条 read_nbi 追加后调用），达 32 提交、在途达 512 Drain。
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

}  // namespace

// fatbin 纯设备编译（ascendc_fatbin_library）无 auto-gen 包装：host 层将参数结构体按字节
// memcpy 进参数块后 aclrtLaunchKernelWithHostArgs 下发，内核实参即参数块本身（不是指向
// 参数块的 GM 指针）。故入口签名与 DsaGatherRmtArgs 字段顺序/类型严格一致（尾置 reserved
// 不参与签名），体内重组为结构体后使用。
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
    DsaRmtStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);  // 每核独立槽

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
    // bs 移位几何（host 保证 2 的幂）：热路径 div/mod 全部替换为移位/与
    uint32_t bsShift = 0;
    while ((1ULL << bsShift) < static_cast<uint64_t>(args->blockSize)) {
        ++bsShift;
    }
    const uint32_t bsMask = args->blockSize - 1U;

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
    uint32_t pending = 0;    // UB 准备缓冲内未提交的 WQEBB（每 read_nbi 追加 1 WQEBB）
    uint32_t committed = 0;  // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain，防 SQ/CQ 溢出）
    uint64_t copied = 0;

    RmtUbCache cache;
    if (RmtUbInit(w.pipe, cache, args)) {
        RmtResolveCache rc;  // 块级解析微缓存：跨 chunk 持久（表 UB 常驻只读，键按请求/逻辑块失效）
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
            // ③ 分级 + ② 4 路展开：同序先解析后投递（后继 pair 的 UB 读延迟与前驱
            // 解析/投递互叠；解析调用序与逐 pair 版完全一致 → 微缓存演化不变）；投递
            // 错误置 ecErr 出循环统一回写（错误后仅延迟 finish，无后续投递/提交）。
            const uint32_t elems = static_cast<uint32_t>(RmtRoundUp(ce - cs, 8));  // 与本 chunk 预取一致
            const uint64_t cnt = RmtCompactChunk(cache, *cur, elems);
            uint64_t ecErr = 0;
            if (cnt == elems) {  // 直通：全命中（向量计数证明），免逐 pair mask 读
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
                while (ecErr == 0 && pair < hi) {  // 尾段（≤3 条）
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
            } else {  // 紧凑：只迭代命中项；保序升序，越上界置 done（组间组内均不再处理）
                bool done = false;
                uint64_t k = 0;
                while (!done && ecErr == 0 && k + 4 <= cnt) {
                    const int32_t kk = static_cast<int32_t>(k);
                    const uint64_t pr0 = cs + static_cast<uint64_t>(cache.compactIdx(kk));
                    const uint64_t pr1 = cs + static_cast<uint64_t>(cache.compactIdx(kk + 1));
                    const uint64_t pr2 = cs + static_cast<uint64_t>(cache.compactIdx(kk + 2));
                    const uint64_t pr3 = cs + static_cast<uint64_t>(cache.compactIdx(kk + 3));
                    const bool act0 = (pr0 >= lo) && (pr0 < hi);
                    const bool act1 = (pr1 >= lo) && (pr1 < hi);
                    const bool act2 = (pr2 >= lo) && (pr2 < hi);
                    const bool act3 = (pr3 >= lo) && (pr3 < hi);
                    RmtPairInfo rp0, rp1, rp2, rp3;
                    bool ok0 = false, ok1 = false, ok2 = false, ok3 = false;
                    if (act0) {
                        ok0 = RmtResolveHit(args, pr0, cache.compactTopk(kk), cache.compactSlots(kk), cache,
                                            kvRecBytes, bsShift, bsMask, rc, rp0);
                    }
                    if (act1) {
                        ok1 = RmtResolveHit(args, pr1, cache.compactTopk(kk + 1), cache.compactSlots(kk + 1),
                                            cache, kvRecBytes, bsShift, bsMask, rc, rp1);
                    }
                    if (act2) {
                        ok2 = RmtResolveHit(args, pr2, cache.compactTopk(kk + 2), cache.compactSlots(kk + 2),
                                            cache, kvRecBytes, bsShift, bsMask, rc, rp2);
                    }
                    if (act3) {
                        ok3 = RmtResolveHit(args, pr3, cache.compactTopk(kk + 3), cache.compactSlots(kk + 3),
                                            cache, kvRecBytes, bsShift, bsMask, rc, rp3);
                    }
                    if (pr3 >= hi) {  // 升序：pr3 ≥ hi ⇒ 本组尾部与后续组全部越界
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
                while (!done && ecErr == 0 && k < cnt) {  // 尾段（≤3 条）
                    const int32_t kk = static_cast<int32_t>(k);
                    const uint64_t pair = cs + static_cast<uint64_t>(cache.compactIdx(kk));
                    if (pair < lo) {  // 核间下边界残段（8 对齐）
                        ++k;
                        continue;
                    }
                    if (pair >= hi) {  // 保序紧凑：越上界即终止
                        break;
                    }
                    RmtPairInfo rp;
                    if (RmtResolveHit(args, pair, cache.compactTopk(kk), cache.compactSlots(kk), cache,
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
            if (ecErr != 0) {  // 统一错误回写（出错误后无后续投递/提交，与逐对版同点终止）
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
    if (pending > 0) {  // 末批提交（Drain 要求 preSqCnt==0）
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            DsaRmtKernelEpilogue();
            return;
        }
    }
    DsaRmtStatusSet(w, 1, copied);  // word1 = 本核搬运 record 数
    int32_t ret = asccomm.drain(bh);  // 单 handle 单次收尾 Drain（单流提交，CQE 顺序自洽）
    if (ret != asc::HCOMM_SUCCESS) {
        DsaRmtStatusFinish(w, 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
        DsaRmtKernelEpilogue();
        return;
    }
    DsaRmtStatusFinish(w, 0);
    DsaRmtKernelEpilogue();
}
