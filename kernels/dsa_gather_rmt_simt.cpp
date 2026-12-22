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
 *   轮次段：每 lane 每轮恰一条 read_nbi（组批集体提交：rank0 规划 SQ 区间、
 *   各 lane 并行写自己的 WQE 槽位、一次 batch_commit 发布；队满先提交已成长次、
 *   rank0 drain 释放后整组重试）。尾轮以重复末条目补齐（幂等重读，计数不含）。
 *
 * 寻址与校验：源 = pool_entry 两跳（batch 行 → 稳定池行 → 源物理块），目标 =
 * slot 一跳；三层校验（索引非负 / 逻辑块不越表宽 / 物理块不越池）+ miss_mask
 * 唯一闸门，全部在 AIV 完成，非法或未命中的 pair 零搬运、不报错。
 *
 * 状态页协议见 common/dsa_rmt_types.h（严格兼容：入口置 E2，轮次全过置 E3，
 * 提交完成置 E4，终态 word0=(1<<32)|errCode、word1=搬运记录数）。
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
constexpr uint64_t DSA_SIMT_CTX_BYTES = 256;      // slice 头部 ctx 区
constexpr uint64_t DSA_SIMT_ENTRY_BYTES = 24;     // 清单条目 {src, dst, pairLen}
// 每核 slice 字节数（python 侧 workspace 分配口径与此一致）
constexpr uint64_t DSA_SIMT_SLICE_BYTES = DSA_SIMT_CTX_BYTES + DSA_SIMT_PAIR_CHUNK * DSA_SIMT_ENTRY_BYTES;

// 入口写、VF 读的 GM ctx（布局 8B 对齐；位置 = workspace + coreId*SLICE 头部）
struct SimtGatherCtx {
    uint64_t pairsBegin;      // 本核 pair 区间
    uint64_t pairsEnd;
    uint64_t topk;            // [numReq*queryCount] int32 源 token 位置
    uint64_t slots;           // [numReq*queryCount] int32 目标 slot
    uint64_t mask;            // [numReq*queryCount] int32 搬运开关
    uint64_t poolIdx;         // [numReq] int32 batch 行→稳定池行
    uint64_t hostTbl;         // [poolCap*W_src] int32 池行→源物理块
    uint64_t resTbl;          // [numReq*W_dst] int32 batch 行→目标物理块
    uint64_t kvAddr;          // [P_src] int64 源物理块→远端 kv 基址
    uint64_t residentKv;      // 本端目标物理块池基址
    uint64_t channel;         // 本核 ChannelHandle（单段恒一通道）
    uint64_t statusSlot;      // 本核状态页槽
    uint64_t kvRecBytes;      // 单记录字节
    uint64_t queryCount;      // 每请求槽位宽
    uint32_t bsShift;         // blockSize 移位几何（host 层校验 2 的幂）
    uint32_t bsMask;
    uint32_t hostPoolCap;     // 池行数
    uint32_t hostTblW;        // 源页表宽
    uint32_t resTblW;         // 目标页表宽
    uint32_t hostBlkNum;      // 源物理块数
    uint32_t resBlkNum;       // 目标物理块数
    uint32_t reserved[3];
};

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
    __gm__ uint8_t *slice, __ubuf__ uint8_t *batchBuf, __ubuf__ uint32_t *counts, __ubuf__ uint64_t *errState)
{
    auto group = cooperative_groups::this_thread_block();
    const uint32_t rank = static_cast<uint32_t>(group.thread_rank());

    const __gm__ SimtGatherCtx *ctx = reinterpret_cast<const __gm__ SimtGatherCtx *>(slice);
    __gm__ SimtEntry *list = reinterpret_cast<__gm__ SimtEntry *>(slice + DSA_SIMT_CTX_BYTES);
    const __gm__ int32_t *topkTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->topk);
    const __gm__ int32_t *slotsTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->slots);
    const __gm__ int32_t *maskTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->mask);
    __gm__ uint64_t *statusSlot = reinterpret_cast<__gm__ uint64_t *>(ctx->statusSlot);

    if (rank == 0) {
        errState[0] = 0;  // 终态错误码（rank0 写，chunk 间经 sync 全员可见）
        errState[1] = 0;  // 重试路径 drain 状态中转
        statusSlot[0] = DSA_RMT_STAGE_INIT_OK;
    }
    group.sync();

    asc::simt::asccomm<> ac;
    uint64_t errCode = 0;
    uint64_t copied = 0;  // rank0 累计：真实命中记录数（不含补齐）
    uint64_t posted = 0;  // rank0 累计：已发布 WQE 数（含补齐，决定收尾 drain）
    int32_t initStatus = ac.init(nullptr, 0);
    if (initStatus != 0) {
        if (rank == 0) {
            statusSlot[1] = 0;
            statusSlot[0] = (1ULL << 32) | (0x2FF + (static_cast<uint64_t>(static_cast<uint32_t>(initStatus)) << 16));
            asc_threadfence();
        }
        return;
    }
    asc::simt::ubc_ctp_batch_handle batch = ac.make_batch_handle(ctx->channel, batchBuf, 256, group);

    for (uint64_t chunkStart = ctx->pairsBegin; chunkStart < ctx->pairsEnd && errCode == 0;) {
        const uint64_t chunkEnd =
            (chunkStart + DSA_SIMT_PAIR_CHUNK < ctx->pairsEnd) ? chunkStart + DSA_SIMT_PAIR_CHUNK : ctx->pairsEnd;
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

            // 轮次段：尾轮以重复末条目补齐（幂等重读同一 src→dst）
            const uint32_t total = (hits + DSA_SIMT_LANES - 1) / DSA_SIMT_LANES * DSA_SIMT_LANES;
            bool pending = false;
            bool failed = false;
            for (uint32_t base = 0; base < total && !failed; base += DSA_SIMT_LANES) {
                const uint32_t idx = base + rank;
                const uint32_t ci = (idx < hits) ? idx : hits - 1;
                const uint64_t eSrc = list[ci].src;
                const uint64_t eDst = list[ci].dst;
                const uint64_t ePairLen = list[ci].pairLen;
                int32_t st = ac.read_nbi(batch, reinterpret_cast<__gm__ void *>(eDst),
                                          reinterpret_cast<__gm__ void *>(eSrc), ePairLen & 0xFFFFFFFFULL, group);
                if (st != 0 && pending) {
                    // 队满：先提交已成长次，rank0 drain 释放 SQ 后整组重试一次
                    const int32_t cs = ac.batch_commit(batch, group);
                    if (cs != 0) {
                        if (rank == 0) {
                            errState[0] = 0x400 + (static_cast<uint64_t>(static_cast<uint32_t>(cs)) & 0xFFFFFF);
                        }
                        failed = true;
                        break;
                    }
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
                pending = true;
            }
            if (!failed && pending) {
                const int32_t cs = ac.batch_commit(batch, group);
                if (cs != 0) {
                    if (rank == 0) {
                        errState[0] = 0x400 + (static_cast<uint64_t>(static_cast<uint32_t>(cs)) & 0xFFFFFF);
                    }
                    failed = true;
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

    uint32_t bsShift = 0;
    while ((1ULL << bsShift) < static_cast<uint64_t>(blockSize)) {
        ++bsShift;
    }
    const __gm__ uint64_t *mcTbl = reinterpret_cast<const __gm__ uint64_t *>(rmtMultiChannels);
    const uint64_t channel = *reinterpret_cast<const __gm__ uint64_t *>(mcTbl[coreId]);

    __gm__ uint8_t *slice = reinterpret_cast<__gm__ uint8_t *>(workspace) + static_cast<uint64_t>(coreId) *
                                                                             DSA_SIMT_SLICE_BYTES;
    __gm__ SimtGatherCtx *ctx = reinterpret_cast<__gm__ SimtGatherCtx *>(slice);
    ctx->pairsBegin = pairBegin;
    ctx->pairsEnd = pairEnd;
    ctx->topk = topkTokenPositions;
    ctx->slots = residentSlots;
    ctx->mask = missMask;
    ctx->poolIdx = requestPoolIndices;
    ctx->hostTbl = hostBlockTable;
    ctx->resTbl = residentBlockTable;
    ctx->kvAddr = rmtKvAddr;
    ctx->residentKv = residentKv;
    ctx->channel = channel;
    ctx->statusSlot = reinterpret_cast<uint64_t>(statusSlot);
    ctx->kvRecBytes = static_cast<uint64_t>(kvDim) * kvElemSize;
    ctx->queryCount = queryCount;
    ctx->bsShift = bsShift;
    ctx->bsMask = blockSize - 1U;
    ctx->hostPoolCap = hostPoolCapacity;
    ctx->hostTblW = hostTableWidth;
    ctx->resTblW = residentTableWidth;
    ctx->hostBlkNum = hostBlkNum;
    ctx->resBlkNum = residentBlkNum;

    // ctx 为入口 scalar store（经 Scalar DCache 写回），async_invoke 不隐含发布屏障：
    // 须先 DSB_DDR 发布至 L2/GM 再启动 VF，否则 lanes 读到 memset 零值向 0 地址解引用
    // （asccomm advance_sq→doorbell 同款生产者纪律；ops-transformer 全仓同构佐证）
    dsb(mem_dsb_t::DSB_DDR);

    alignas(128) __ubuf__ uint64_t batchBuffer[32];
    alignas(16) __ubuf__ uint32_t counts[DSA_SIMT_LANES + 1];
    alignas(16) __ubuf__ uint64_t errState[4];

    // ascendc 管线 dim3 版 asc_vf_call 被宏门控（NPU_COMPILER_INTERNAL_PURE_SIMT），
    // 直调编译器指定的正路 cce::async_invoke（与 simt_api 内部实现同构）
    cce::async_invoke<DsaGatherRmtVf>(dim3(DSA_SIMT_LANES), slice,
                                      reinterpret_cast<__ubuf__ uint8_t *>(batchBuffer), counts, errState);
    DsaRmtKernelEpilogue();
}
