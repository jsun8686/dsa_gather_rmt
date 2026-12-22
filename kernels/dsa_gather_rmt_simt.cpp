/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_gather_rmt：批量回源读（SIMT 单一模型，块拉取 + 本地重分布）。按 miss_mask
 * 逐记录从远端内存池回源 per-token 记录（kv‖rope 拼接单条），URMA 单边读。
 *
 * 执行模型：__global__ __aicore__ 入口按核均分 pair（request × query 槽位），
 * 每核 cce::async_invoke 起 1024-lane 协作组驱动本核通道（multi_channel_entity
 * 首字段 = channels[0]，单通道/核；多段路由为后续项）。
 *
 * chunk 两相结构（workspace 动态容量，逐 chunk 复用）：
 *   准备段：lane 各扫本核 pair 区间的连续子块——计数遍（mask）→ rank0 前缀 →
 *   解析遍（查表 + 三层校验）把命中解析为 {dst, blkOff=(blk<<32|off),
 *   pairLen=(p<<32|len)} 写进 GM 工作清单；解析失败写 len=0 哨兵（重分布
 *   静默跳过——零搬运语义同直读路径，且清单无空洞）。
 *   波次段（块拉取，CQE 摊薄）：按源块序号区间逐波整块读——每波 32 块由
 *   warp0 子组各 lane 一条 read_nbi（整块字节）入 staging 环半区，子组提交 →
 *   rank0 单 lane drain → 全员 lane 并行把本波命中记录从 staging 拷到目标
 *   （8B 波拷贝）。组批 API 契约"每请求必须生成 CQE"（impl 静态断言）使每
 *   记录一 CQE 的完成侧固定价（实测 ~470ns/条）成为瓶颈；块拉取把它摊薄到
 *   每块一份——命中密度 ≥1 时 WQE/CQE 数除以块内命中数，代价为整块读的
 *   带宽浪费（引擎带宽远非约束）。多 chunk 时池按 chunk 重拉（波次按块区间
 *   不感知 chunk 归属；python 侧按 pair 数定容清单，单 chunk 即零浪费）。
 *
 * 寻址与校验：源 = pool_entry 两跳（batch 行 → 稳定池行 → 源物理块），目标 =
 * slot 一跳；三层校验（索引非负 / 逻辑块不越表宽 / 物理块不越池）+ miss_mask
 * 唯一闸门，全部在 AIV 完成，非法或未命中的 pair 零搬运、不报错。
 *
 * 状态页协议见 common/dsa_rmt_types.h（严格兼容：入口 E1 活性回声为瞬态，VF
 * 置 E2，波次全过置 E3，重分布完成置 E4，终态 word0=(1<<32)|errCode、
 * word1=搬运记录数）。
 * 错误码：0x2xx=read_nbi（[16:24]=通信库返回码；低位=波内块序）、
 * 0x4xx=batch_commit、0x5xx=drain（[16:24]=通信库返回码）。
 */

#include "kernel_common.h"

#include "simt_api/asc_simt.h"
#include "simt_api/cooperative_groups.h"

#include "asccomm/asccomm_simt.h"

namespace {

constexpr uint32_t DSA_SIMT_LANES = 1024;  // 组宽（微基准实测：1024 lane 整链 23.3ns/请求，128 lane 46.8）
// 波次/staging 布局常量与 python/host 三端同源（common/dsa_rmt_types.h）：
// slice = ctx 区(256B) + 清单(listEntries × 24B) + staging 环(2 半区 × 32 槽 × blkBytes)

// GM 工作清单条目（解析完成态）
struct SimtEntry {
    uint64_t dst;      // 本端目标地址
    uint64_t blkOff;   // (源物理块号 << 32) | 块内记录偏移（波次定位 + staging 索引）
    uint64_t pairLen;  // (pairIdx << 32) | 记录字节数（len=0 为解析失败哨兵）
};

// 命中解析（GM 表直读，语义同直读路径）：失败返回 false（调用方写哨兵）
__simt_callee__ inline bool DsaSimtResolveHit(const __gm__ SimtGatherCtx *ctx, uint64_t pair, int32_t token,
                                               int32_t slot, uint64_t &blkOut, uint64_t &dstOut)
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
    blkOut = (static_cast<uint64_t>(static_cast<uint32_t>(srcBlk)) << 32) | srcOff;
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
        errState[1] = 0;  // drain 状态中转
        statusSlot[0] = DSA_RMT_STAGE_INIT_OK;
    }
    group.sync();

    asc::simt::asccomm<> ac;
    uint64_t errCode = 0;
    uint64_t copied = 0;  // rank0 累计：真实命中记录数（哨兵不含）
    int32_t initStatus = ac.init(nullptr, 0);
    if (initStatus != 0) {
        if (rank == 0) {
            statusSlot[1] = 0;
            statusSlot[0] = (1ULL << 32) | (0x2FF + (static_cast<uint64_t>(static_cast<uint32_t>(initStatus)) << 16));
            asc_threadfence();
        }
        return;
    }

    // 波次几何：整块字节数、staging 环基址（slice 内清单之后）、总波数
    const uint64_t blkBytes = (1ULL << ctx->bsShift) * ctx->kvRecBytes;
    __gm__ uint8_t *staging = listBase + ctx->listEntries * DSA_SIMT_LIST_ENTRY_BYTES;
    const __gm__ int64_t *kvAddrTbl = reinterpret_cast<const __gm__ int64_t *>(ctx->kvAddr);
    const uint64_t waves = (ctx->hostBlkNum + DSA_SIMT_WAVE_SLOTS - 1) / DSA_SIMT_WAVE_SLOTS;

    // 波次批：warp0 子组（32 lane）集体持有；其余 lane 不参与子组集体调用
    auto sub = cooperative_groups::tiled_partition<DSA_SIMT_WAVE_SLOTS>(group);
    asc::simt::ubc_ctp_batch_handle waveBatch{};
    if (rank < DSA_SIMT_WAVE_SLOTS) {
        waveBatch = ac.make_batch_handle(channel, batchBuf, 256, sub);
    }

    for (uint64_t chunkStart = pairBegin; chunkStart < pairEnd && errCode == 0;) {
        const uint64_t chunkEnd =
            (chunkStart + ctx->listEntries < pairEnd) ? chunkStart + ctx->listEntries : pairEnd;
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
        const uint32_t jBegin = counts[rank];
        const uint32_t jEnd = (rank + 1 < DSA_SIMT_LANES) ? counts[rank + 1] : counts[DSA_SIMT_LANES];

        if (hits > 0) {
            // 解析遍：命中项完整解析进清单（失败写 len=0 哨兵——清单无空洞）
            uint32_t j = jBegin;
            for (uint64_t p = lo; p < hi; ++p) {
                if (maskTbl[p] == 0) {
                    continue;
                }
                uint64_t blkOff = 0;
                uint64_t dst = 0;
                if (DsaSimtResolveHit(ctx, p, topkTbl[p], slotsTbl[p], blkOff, dst)) {
                    list[j].dst = dst;
                    list[j].blkOff = blkOff;
                    list[j].pairLen = (p << 32) | ctx->kvRecBytes;
                } else {
                    list[j].dst = 0;
                    list[j].blkOff = 0;
                    list[j].pairLen = p << 32;  // 哨兵：len=0
                }
                ++j;
            }
            group.sync();

            // 波次段：按块区间整块拉取 + 本地重分布（每波 32 块，串行 drain 屏障）
            for (uint64_t w = 0; w < waves && errCode == 0; ++w) {
                const uint64_t wStart = w * DSA_SIMT_WAVE_SLOTS;
                const uint64_t wEnd = (wStart + DSA_SIMT_WAVE_SLOTS < ctx->hostBlkNum) ?
                                          wStart + DSA_SIMT_WAVE_SLOTS : ctx->hostBlkNum;
                __gm__ uint8_t *ringHalf = staging + (w & 1) * DSA_SIMT_WAVE_SLOTS * blkBytes;

                // 发布：warp0 各 lane 一块（尾波重复末块幂等补齐，占位槽不被读）
                if (rank < DSA_SIMT_WAVE_SLOTS) {
                    uint64_t b = wStart + rank;
                    if (b >= wEnd) {
                        b = wEnd - 1;  // 幂等重读同块
                    }
                    const uint64_t src = static_cast<uint64_t>(kvAddrTbl[b]);
                    __gm__ void *slot = reinterpret_cast<__gm__ void *>(ringHalf + rank * blkBytes);
                    int32_t st = ac.read_nbi(waveBatch, slot, reinterpret_cast<__gm__ void *>(src), blkBytes, sub);
                    if (st == 0) {
                        const int32_t cs = ac.batch_commit(waveBatch, sub);
                        if (cs != 0) {
                            errState[0] = 0x400 + (static_cast<uint64_t>(static_cast<uint32_t>(cs)) & 0xFFFFFF);
                        }
                    } else {
                        errState[0] = 0x200 + (b & 0xFF) +
                                      (static_cast<uint64_t>(static_cast<uint32_t>(st)) << 16);
                    }
                }
                group.sync();
                if (rank == 0) {
                    errState[1] = static_cast<uint64_t>(static_cast<int64_t>(ac.drain(waveBatch)));
                }
                group.sync();
                const int32_t ds = static_cast<int32_t>(static_cast<int64_t>(errState[1]));
                if (ds != 0) {
                    errState[0] = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                }
                errCode = errState[0];
                if (errCode != 0) {
                    break;
                }

                // 重分布：本波命中记录 staging→dst（哨兵跳过；非本波区间跳过）
                for (uint32_t j = jBegin; j < jEnd; ++j) {
                    const uint64_t eLen = list[j].pairLen & 0xFFFFFFFFULL;
                    if (eLen == 0) {
                        continue;
                    }
                    const uint64_t blk = list[j].blkOff >> 32;
                    if (blk < wStart || blk >= wEnd) {
                        continue;
                    }
                    const __gm__ uint8_t *srcP = ringHalf + (blk - wStart) * blkBytes +
                                                 (list[j].blkOff & 0xFFFFFFFFULL) * ctx->kvRecBytes;
                    __gm__ uint8_t *dstP = reinterpret_cast<__gm__ uint8_t *>(list[j].dst);
                    for (uint64_t k = 0; k < eLen; k += sizeof(uint64_t)) {
                        *reinterpret_cast<__gm__ uint64_t *>(dstP + k) =
                            *reinterpret_cast<const __gm__ uint64_t *>(srcP + k);
                    }
                }
                group.sync();
            }
        }

        // 真实记录数（len>0）清点：word1 口径
        uint32_t realCnt = 0;
        for (uint32_t j = jBegin; j < jEnd; ++j) {
            if ((list[j].pairLen & 0xFFFFFFFFULL) != 0) {
                ++realCnt;
            }
        }
        counts[rank] = realCnt;
        group.sync();
        if (rank == 0) {
            uint32_t sum = 0;
            for (uint32_t i = 0; i < DSA_SIMT_LANES; ++i) {
                sum += counts[i];
            }
            copied += sum;
        }
        chunkStart = chunkEnd;
        group.sync();
    }

    if (rank == 0) {
        if (errCode == 0) {
            statusSlot[0] = DSA_RMT_STAGE_QUEUE_OK;   // E3：波次全过
            statusSlot[0] = DSA_RMT_STAGE_COMMIT_OK;  // E4：重分布完成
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

    // slice 步长从 host 预置 ctx 推导（python/host/kernel 三端同源公式）
    const __gm__ SimtGatherCtx *ctx = reinterpret_cast<const __gm__ SimtGatherCtx *>(workspace);
    const uint64_t blkBytes = (1ULL << ctx->bsShift) * ctx->kvRecBytes;
    const uint64_t sliceBytes = DSA_SIMT_CTX_BYTES + ctx->listEntries * DSA_SIMT_LIST_ENTRY_BYTES +
                                DSA_SIMT_RING_WAVES * DSA_SIMT_WAVE_SLOTS * blkBytes;
    __gm__ uint8_t *slice = reinterpret_cast<__gm__ uint8_t *>(workspace) + static_cast<uint64_t>(coreId) *
                                                                              sliceBytes;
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
