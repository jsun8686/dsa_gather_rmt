/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_gather_rmt：批量回源读（SIMT 单一模型）。按 miss_mask 逐记录从远端内存池
 * 读取 per-token 记录（kv‖rope 拼接单条），URMA 单边读直写本端 resident 物理块池。
 *
 * 执行模型：__global__ __aicore__ 入口按核均分 pair（request × query 槽位），
 * 每核 cce::async_invoke 起 1024-lane 协作组驱动本核通道（multi_channel_entity 首字段
 * = channels[0]，单通道/核；多段路由为后续项）。
 *
 * chunk 两相结构（workspace 定容，逐 chunk 复用）：
 *   准备段：lane 各扫本核 pair 区间的连续子块——计数遍（mask）→ rank0 前缀 →
 *   解析遍（查表 + 三层校验，非法/未命中静默跳过，语义与直读路径一致）把命中
 *   完整解析为 {src, dst, pairIdx<<32|len} 写进 GM 工作清单；
 *   轮次段（滚动流水，旧版提交纪律的组宽放大）：每 lane 每轮恰一条 read_nbi →
 *   立即组批发布（每轮一次 batch_commit，引擎持续有粮）；在途达界护（4096）由
 *   rank0 单 lane drain、全员 sync 停等（停等期引擎消化在途）；收尾一次 drain；
 *   队满兜底：rank0 drain 释放后整组重试一次。尾轮以重复末条目补齐（幂等重读，
 *   计数不含）。
 *
 * ctx 生产者 = host（07 形态：提交时预置 workspace 头部 workspace+0，各核共享，
 * VF 直读；入口不写 GM——"入口 scalar store → VF lane 读"无管线先例，实测
 * 不可见，为本内核首次崩溃的根因，勿回退此形态）。
 * 已知后续项：解析失败静默跳过会在清单留洞（轮次按命中计数读满区间）；
 * 生产加固须哨兵或双解析方案，且不得破坏轮次段"全员一致发布"不变量。
 *
 * 寻址与校验：源 = pool_entry 两跳（batch 行 → 稳定池行 → 源物理块），目标 =
 * slot 一跳；三层校验（索引非负 / 逻辑块不越表宽 / 物理块不越池）+ miss_mask
 * 唯一闸门，全部在 AIV 完成，非法或未命中的 pair 零搬运、不报错。
 *
 * 状态页协议见 common/dsa_rmt_types.h（严格兼容：入口 E1 活性回声为瞬态，VF
 * 置 E2，轮次全过置 E3，提交完成置 E4，终态 word0=(1<<32)|errCode、
 * word1=搬运记录数）。
 * 错误码：0x2xx=read_nbi（[16:24]=通信库返回码；低位 pair 归因为该轮 rank0
 * 条目——组批失败为组一致，无法逐 lane 定位）、0x4xx=batch_commit、
 * 0x5xx=drain（[16:24]=通信库返回码）。
 */

#include "kernel_common.h"

#include "simt_api/asc_simt.h"
#include "simt_api/cooperative_groups.h"

#include "asccomm/asccomm_simt.h"

namespace {

constexpr uint32_t DSA_SIMT_LANES = 1024;         // 组宽（微基准实测：1024 lane 整链 23.3ns/请求，128 lane 46.8）
constexpr uint64_t DSA_SIMT_PAIR_CHUNK = 32768;   // 每 chunk pair 上限（=清单容量）
constexpr uint32_t DSA_SIMT_DRAIN_LIMIT = 4096;   // 在途界护：已提交未 drain 的 WQE 数（提交速率 34.7M/s >
                                                  // 引擎消化，界护只为防饿死断流与 SQ/CQ 溢出；旧版纪律 512
                                                  // 的组宽放大版，4096+1024 < jetty sqDepth 8192 留余量）
constexpr uint64_t DSA_SIMT_CTX_BYTES = 256;      // slice 头部保留区（core0=共享 ctx；核 1+ 为对齐垫片）
constexpr uint64_t DSA_SIMT_ENTRY_BYTES = 24;     // 清单条目 {src, dst, pairLen}
// 每核 slice 字节数（python 侧 workspace 分配口径与此一致）
constexpr uint64_t DSA_SIMT_SLICE_BYTES = DSA_SIMT_CTX_BYTES + DSA_SIMT_PAIR_CHUNK * DSA_SIMT_ENTRY_BYTES;

// ctx（SimtGatherCtx）定义于 common/dsa_rmt_types.h：host 预置、VF 直读（07 形态）

// GM 工作清单条目（解析完成态）
struct SimtEntry {
    uint64_t src;      // 远端源地址
    uint64_t dst;      // 本端目标地址
    uint64_t pairLen;  // (pairIdx << 32) | len（len ≤ 4GB）
};

// 命中解析（GM 表直读，语义同直读路径）：失败静默跳过（零搬运、不报错）
__simt_callee__ inline bool DsaSimtResolveHit(const __gm__ SimtGatherCtx *ctx, uint64_t pair, int32_t token,
                                               int32_t slot, uint64_t &srcOut, uint64_t &dstOut)
{
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t reqId = static_cast<uint32_t>(pair / ctx->queryCount);
    const __gm__ int32_t *poolIdxTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->poolIdx);
    const int32_t poolEntry = poolIdxTbl[reqId];
    if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= ctx->hostPoolCap) {
        return false;
    }
    const uint32_t srcLogical = static_cast<uint32_t>(token) >> ctx->bsShift;
    const uint32_t srcOff = static_cast<uint32_t>(token) & ctx->bsMask;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) >> ctx->bsShift;
    const uint32_t dstOff = static_cast<uint32_t>(slot) & ctx->bsMask;
    if (srcLogical >= ctx->hostTblW || dstLogical >= ctx->resTblW) {
        return false;
    }
    const __gm__ int32_t *hostTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->hostTbl);
    const int32_t srcBlk = hostTbl[static_cast<uint64_t>(poolEntry) * ctx->hostTblW + srcLogical];
    const __gm__ int32_t *resTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->resTbl);
    const int32_t dstBlk = resTbl[static_cast<uint64_t>(reqId) * ctx->resTblW + dstLogical];
    if (srcBlk < 0 || static_cast<uint32_t>(srcBlk) >= ctx->hostBlkNum || dstBlk < 0 ||
        static_cast<uint32_t>(dstBlk) >= ctx->resBlkNum) {
        return false;
    }
    const __gm__ int64_t *kvAddrTbl = reinterpret_cast<const __gm__ int64_t *>(ctx->kvAddr);
    srcOut = static_cast<uint64_t>(kvAddrTbl[srcBlk]) + static_cast<uint64_t>(srcOff) * ctx->kvRecBytes;
    dstOut = ctx->residentKv + ((static_cast<uint64_t>(dstBlk) << ctx->bsShift) + dstOff) * ctx->kvRecBytes;
    return true;
}

__simt_vf__ __launch_bounds__(DSA_SIMT_LANES) inline void DsaGatherRmtVf(
    const __gm__ SimtGatherCtx *ctx, __gm__ uint8_t *listBase, __gm__ uint64_t *statusSlot, uint64_t channel,
    uint64_t pairBegin, uint64_t pairEnd, __ubuf__ uint8_t *batchBuf, __ubuf__ uint32_t *counts,
    __ubuf__ uint64_t *errState)
{
    auto group = cooperative_groups::this_thread_block();
    const uint32_t rank = static_cast<uint32_t>(group.thread_rank());

    __gm__ SimtEntry *list = reinterpret_cast<__gm__ SimtEntry *>(listBase);
    const __gm__ int32_t *topkTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->topk);
    const __gm__ int32_t *slotsTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->slots);
    const __gm__ int32_t *maskTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->mask);

    if (rank == 0) {
        errState[0] = 0;  // 终态错误码（rank0 写，chunk 间经 sync 全员可见）
        errState[1] = 0;  // 重试路径 drain 状态中转
        statusSlot[0] = DSA_RMT_STAGE_INIT_OK;
    }
    group.sync();

    asc::simt::asccomm<> ac;
    uint64_t errCode = 0;
    uint64_t copied = 0;   // rank0 累计：真实命中记录数（不含补齐）
    uint64_t posted = 0;   // rank0 累计：已发布 WQE 数（含补齐，决定收尾 drain）
    uint32_t committed = 0;  // 已提交未 drain 的在途 WQE 数（各 lane 本地同构计数，跨 chunk 累计）
    int32_t initStatus = ac.init(nullptr, 0);
    if (initStatus != 0) {
        if (rank == 0) {
            statusSlot[1] = 0;
            statusSlot[0] = (1ULL << 32) | (0x2FF + (static_cast<uint64_t>(static_cast<uint32_t>(initStatus)) << 16));
            asc_threadfence();
        }
        return;
    }
    asc::simt::ubc_ctp_batch_handle batch = ac.make_batch_handle(channel, batchBuf, 256, group);

    for (uint64_t chunkStart = pairBegin; chunkStart < pairEnd && errCode == 0;) {
        const uint64_t chunkEnd =
            (chunkStart + DSA_SIMT_PAIR_CHUNK < pairEnd) ? chunkStart + DSA_SIMT_PAIR_CHUNK : pairEnd;
        const uint64_t chunkPairs = chunkEnd - chunkStart;

        // 计数遍：lane 各扫连续子块（行 locality 私有）
        const uint64_t laneBlk = (chunkPairs + DSA_SIMT_LANES - 1) / DSA_SIMT_LANES;
        const uint64_t lo = chunkStart + static_cast<uint64_t>(rank) * laneBlk;
        const uint64_t hi = (lo + laneBlk < chunkEnd) ? lo + laneBlk : chunkEnd;
        uint32_t cnt = 0;
        for (uint64_t p = lo; p < hi; ++p) {
            if (maskTbl[p] != 0) {
                ++cnt;
            }
        }
        counts[rank] = cnt;
        group.sync();
        if (rank == 0) {  // 前缀（就地覆写为偏移），counts[LANES] = 总命中
            uint32_t sum = 0;
            for (uint32_t i = 0; i < DSA_SIMT_LANES; ++i) {
                const uint32_t c = counts[i];
                counts[i] = sum;
                sum += c;
            }
            counts[DSA_SIMT_LANES] = sum;
        }
        group.sync();
        const uint32_t hits = counts[DSA_SIMT_LANES];

        if (hits > 0) {
            // 解析遍：命中项完整解析进清单（失败静默跳过）
            uint32_t j = counts[rank];
            for (uint64_t p = lo; p < hi; ++p) {
                if (maskTbl[p] == 0) {
                    continue;
                }
                uint64_t src = 0;
                uint64_t dst = 0;
                if (DsaSimtResolveHit(ctx, p, topkTbl[p], slotsTbl[p], src, dst)) {
                    list[j].src = src;
                    list[j].dst = dst;
                    list[j].pairLen = (p << 32) | ctx->kvRecBytes;
                    ++j;
                }
            }
            group.sync();

            // 轮次段（滚动流水，旧版提交纪律的组宽放大）：每轮发布一次，引擎持续有粮；
            // 在途达界护由 rank0 drain、全员停等（停等期引擎消化在途）。尾轮以重复末条目
            // 补齐（幂等重读，计数不含）。
            const uint32_t total = (hits + DSA_SIMT_LANES - 1) / DSA_SIMT_LANES * DSA_SIMT_LANES;
            bool failed = false;
            for (uint32_t base = 0; base < total && !failed; base += DSA_SIMT_LANES) {
                const uint32_t idx = base + rank;
                const uint32_t ci = (idx < hits) ? idx : hits - 1;
                const uint64_t eSrc = list[ci].src;
                const uint64_t eDst = list[ci].dst;
                const uint64_t ePairLen = list[ci].pairLen;
                int32_t st = ac.read_nbi(batch, reinterpret_cast<__gm__ void *>(eDst),
                                          reinterpret_cast<__gm__ void *>(eSrc), ePairLen & 0xFFFFFFFFULL, group);
                if (st != 0) {
                    // 队满兜底（界护收紧后不应触发）：前轮均已发布且失败轮零追加（组一致），
                    // rank0 drain 释放 SQ 后整组重试一次
                    if (rank == 0) {
                        errState[1] = static_cast<uint64_t>(static_cast<int64_t>(ac.drain(batch)));
                    }
                    group.sync();
                    const int32_t ds = static_cast<int32_t>(static_cast<int64_t>(errState[1]));
                    if (ds != 0) {
                        if (rank == 0) {
                            errState[0] = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                        }
                        failed = true;
                        break;
                    }
                    committed = 0;
                    st = ac.read_nbi(batch, reinterpret_cast<__gm__ void *>(eDst),
                                     reinterpret_cast<__gm__ void *>(eSrc), ePairLen & 0xFFFFFFFFULL, group);
                }
                if (st != 0) {
                    if (rank == 0) {
                        errState[0] = 0x200 + ((ePairLen >> 32) & 0xFF) +
                                      (static_cast<uint64_t>(static_cast<uint32_t>(st)) << 16);
                    }
                    failed = true;
                    break;
                }
                // 每轮立即发布（滚动门铃；提交速率 34.7M/s 远超引擎消化，发布侧永不积压）
                const int32_t cs = ac.batch_commit(batch, group);
                if (cs != 0) {
                    if (rank == 0) {
                        errState[0] = 0x400 + (static_cast<uint64_t>(static_cast<uint32_t>(cs)) & 0xFFFFFF);
                    }
                    failed = true;
                    break;
                }
                committed += DSA_SIMT_LANES;
                if (committed >= DSA_SIMT_DRAIN_LIMIT) {
                    // 在途界护：rank0 单 lane drain（契约：单 lane 且全体发帖已返回），
                    // 其余 lane 停等——停等期引擎消化在途，CQE 堆积随之有界
                    if (rank == 0) {
                        errState[1] = static_cast<uint64_t>(static_cast<int64_t>(ac.drain(batch)));
                    }
                    group.sync();
                    const int32_t ds = static_cast<int32_t>(static_cast<int64_t>(errState[1]));
                    if (ds != 0) {
                        if (rank == 0) {
                            errState[0] = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                        }
                        failed = true;
                        break;
                    }
                    committed = 0;
                }
            }
            if (!failed && rank == 0) {
                copied += hits;
                posted += total;
            }
        }
        group.sync();
        errCode = errState[0];
        chunkStart = chunkEnd;
    }

    if (rank == 0) {
        if (errCode == 0) {
            statusSlot[0] = DSA_RMT_STAGE_QUEUE_OK;
            if (posted > 0) {
                const int32_t ds = ac.drain(batch);
                if (ds != 0) {
                    errCode = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                }
            }
        }
        if (errCode == 0) {
            statusSlot[0] = DSA_RMT_STAGE_COMMIT_OK;
            statusSlot[1] = copied;
        }
        statusSlot[0] = (1ULL << 32) | (errCode & 0xFFFFFFFF);
        asc_threadfence();
    }
}

}  // namespace

extern "C" __global__ __aicore__ void dsa_gather_rmt(
    uint64_t residentKv, uint64_t residentBlockTable, uint64_t hostBlockTable,
    uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots, uint64_t missMask,
    uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t statusGm,
    uint64_t workspace, uint32_t numRequests, uint32_t queryCount, uint32_t blockSize, uint32_t kvDim,
    uint32_t kvElemSize, uint32_t hostPoolCapacity, uint32_t hostTableWidth, uint32_t residentTableWidth,
    uint32_t hostBlkNum, uint32_t residentBlkNum)
{
    (void)rmtChannelIdx;  // 单段拓扑：每核恒一通道（多段路由为后续项）
    // 其余表指针/几何实参经 ctx 由 host 预置（见 workspace 头部），入口不再触碰
    (void)residentKv;
    (void)residentBlockTable;
    (void)hostBlockTable;
    (void)requestPoolIndices;
    (void)topkTokenPositions;
    (void)residentSlots;
    (void)missMask;
    (void)rmtKvAddr;
    (void)blockSize;
    (void)kvDim;
    (void)kvElemSize;
    (void)hostPoolCapacity;
    (void)hostTableWidth;
    (void)residentTableWidth;
    (void)hostBlkNum;
    (void)residentBlkNum;
    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreCount = GetBlockNum();
    const uint64_t pairCount = static_cast<uint64_t>(numRequests) * queryCount;
    const uint64_t pairsPerCore = pairCount / coreCount;
    const uint64_t tailCores = pairCount % coreCount;
    const uint64_t pairBegin =
        static_cast<uint64_t>(coreId) * pairsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t pairEnd = pairBegin + pairsPerCore + (coreId < tailCores ? 1 : 0);

    __gm__ uint64_t *statusSlot = reinterpret_cast<__gm__ uint64_t *>(statusGm + static_cast<uint64_t>(coreId) * 64);

    if (pairBegin >= pairEnd) {
        statusSlot[1] = 0;
        statusSlot[0] = 1ULL << 32;
        DsaRmtKernelEpilogue();
        return;
    }

    const __gm__ uint64_t *mcTbl = reinterpret_cast<const __gm__ uint64_t *>(rmtMultiChannels);
    const uint64_t channel = *reinterpret_cast<const __gm__ uint64_t *>(mcTbl[coreId]);

    __gm__ uint8_t *slice = reinterpret_cast<__gm__ uint8_t *>(workspace) + static_cast<uint64_t>(coreId) *
                                                                              DSA_SIMT_SLICE_BYTES;
    __gm__ uint8_t *listBase = slice + DSA_SIMT_CTX_BYTES;

    // 诊断回声（崩溃取证保险丝）：入口实收的 workspace 实参值 + 活性标记落状态页，
    // DSB 发布（host DMA 可读）。正常流程随后被 VF 的 E2/终态覆盖。
    statusSlot[1] = workspace;
    statusSlot[0] = DSA_RMT_STAGE_ENTRY_ALIVE;
    dsb(mem_dsb_t::DSB_DDR);

    alignas(128) __ubuf__ uint64_t batchBuffer[32];
    alignas(16) __ubuf__ uint32_t counts[DSA_SIMT_LANES + 1];
    alignas(16) __ubuf__ uint64_t errState[4];

    // ctx 为 host 预置（07 形态，workspace 头部 workspace+0，各核共享），VF 直读；
    // 入口不写 GM。ascendc 管线 dim3 版 asc_vf_call 被宏门控，直调编译器指定的
    // 正路 cce::async_invoke（与 simt_api 内部实现同构）
    cce::async_invoke<DsaGatherRmtVf>(dim3(DSA_SIMT_LANES),
                                      reinterpret_cast<const __gm__ SimtGatherCtx *>(workspace), listBase,
                                      statusSlot, channel, pairBegin, pairEnd,
                                      reinterpret_cast<__ubuf__ uint8_t *>(batchBuffer), counts, errState);
    DsaRmtKernelEpilogue();
}
