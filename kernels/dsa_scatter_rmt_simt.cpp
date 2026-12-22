/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_scatter_rmt：批量块写（SIMT 单一模型）。将设备侧源物理块整块写入远端
 * 内存池目标块（拷贝清单由调用方分配器给定：srcBlkList[i] → dstBlkList[i]，
 * 每块一条 write_nbi）。
 *
 * 执行模型：__global__ __vector__ 入口按核均分块区间，每核 cce::async_invoke 起
 * 1024-lane 协作组驱动本核通道（multi_channel_entity 首字段 = channels[0]，
 * 单通道/核；多段路由为后续项）。
 *
 * 两段：预校验遍（lane 各扫连续子块，非法表项记 lane 内线性首个，rank0 扫
 * 128 槽取最小——与逐项串行同构的首错归因；非法不静默丢写，报 0x1xx 出口）
 * → 轮次段（每 lane 每轮恰一条 write_nbi，块地址就地解析；尾轮重复末条目
 * 补齐——幂等整块重写；组批集体提交，队满提交-释放-重试）。
 *
 * 寻址（各一跳）：源 = srcKv + srcBlk × blockSize × kvRecBytes；目标 =
 * rmtKvAddr[dstBlk]。校验：srcBlk/dstBlk 非负且不越池（[16:24]=1 源侧 /
 * 2 目标侧，低 8 位块序低位）。
 *
 * 状态页协议见 common/dsa_rmt_types.h（严格兼容）。错误码：0x1xx=块表项非法、
 * 0x2xx=write_nbi（[16:24]=通信库返回码；低位块序归因为该轮 rank0 条目）、
 * 0x4xx=batch_commit、0x5xx=drain（[16:24]=通信库返回码）。
 */

#include "kernel_common.h"

#include "simt_api/asc_simt.h"
#include "simt_api/cooperative_groups.h"

#include "asccomm/asccomm_simt.h"

namespace {

constexpr uint32_t DSA_SIMT_LANES = 1024;

__simt_vf__ __launch_bounds__(DSA_SIMT_LANES) inline void DsaScatterRmtVf(
    __gm__ uint64_t *statusSlot, uint64_t srcKv, const __gm__ int32_t *srcBlkTbl, const __gm__ int32_t *dstBlkTbl,
    const __gm__ int64_t *kvAddrTbl, uint64_t channel, uint64_t blkBegin, uint64_t blkEnd, uint64_t kvBlkBytes,
    uint32_t srcBlkNum, uint32_t dstBlkNum, __ubuf__ uint8_t *batchBuf, __ubuf__ uint64_t *errState,
    __ubuf__ uint64_t *firstInv)
{
    auto group = cooperative_groups::this_thread_block();
    const uint32_t rank = static_cast<uint32_t>(group.thread_rank());

    if (rank == 0) {
        errState[0] = 0;  // 终态错误码（rank0 写，经 sync 全员可见）
        errState[1] = 0;  // 重试路径 drain 状态中转
        statusSlot[0] = DSA_RMT_STAGE_INIT_OK;
    }
    group.sync();

    const uint64_t coreBlks = blkEnd - blkBegin;

    // 预校验遍：lane 各扫连续子块；首个非法记 (side<<32)|绝对块序，无非法记全 1
    const uint64_t laneBlk = (coreBlks + DSA_SIMT_LANES - 1) / DSA_SIMT_LANES;
    const uint64_t lo = blkBegin + static_cast<uint64_t>(rank) * laneBlk;
    const uint64_t hi = (lo + laneBlk < blkEnd) ? lo + laneBlk : blkEnd;
    uint64_t inv = ~0ULL;
    for (uint64_t i = lo; i < hi; ++i) {
        const int32_t srcBlk = srcBlkTbl[i];
        if (srcBlk < 0 || static_cast<uint32_t>(srcBlk) >= srcBlkNum) {
            inv = (1ULL << 32) | i;
            break;
        }
        const int32_t dstBlk = dstBlkTbl[i];
        if (dstBlk < 0 || static_cast<uint32_t>(dstBlk) >= dstBlkNum) {
            inv = (2ULL << 32) | i;
            break;
        }
    }
    firstInv[rank] = inv;
    group.sync();
    if (rank == 0) {  // 线性首错（与逐项串行同构）
        uint64_t best = ~0ULL;
        for (uint32_t i = 0; i < DSA_SIMT_LANES; ++i) {
            if (firstInv[i] < best) {
                best = firstInv[i];
            }
        }
        if (best != ~0ULL) {
            errState[0] = 0x100 + (best & 0xFF) + ((best >> 32) << 16);
        }
    }
    group.sync();
    const uint64_t preErr = errState[0];

    uint64_t errCode = preErr;
    uint64_t posted = 0;  // rank0 累计：已发布 WQE 数（含补齐，决定收尾 drain）
    if (errCode == 0) {
        asc::simt::asccomm<> ac;
        int32_t initStatus = ac.init(nullptr, 0);
        if (initStatus != 0) {
            errCode = 0x2FF + (static_cast<uint64_t>(static_cast<uint32_t>(initStatus)) << 16);
        } else {
            asc::simt::ubc_ctp_batch_handle batch = ac.make_batch_handle(channel, batchBuf, 256, group);

            // 轮次段：尾轮重复末条目补齐（幂等整块重写，计数不含）
            const uint32_t total = (coreBlks + DSA_SIMT_LANES - 1) / DSA_SIMT_LANES * DSA_SIMT_LANES;
            bool pending = false;
            bool failed = false;
            for (uint32_t base = 0; base < total && !failed; base += DSA_SIMT_LANES) {
                const uint32_t idx = base + rank;
                const uint64_t i = (idx < coreBlks) ? blkBegin + idx : blkEnd - 1;
                const uint32_t blk = static_cast<uint32_t>(i);
                const int32_t srcBlk = srcBlkTbl[i];
                const int32_t dstBlk = dstBlkTbl[i];
                const __gm__ void *src = reinterpret_cast<const __gm__ void *>(
                    reinterpret_cast<uint64_t>(srcKv) + static_cast<uint64_t>(srcBlk) * kvBlkBytes);
                const __gm__ void *dst = reinterpret_cast<const __gm__ void *>(kvAddrTbl[dstBlk]);
                int32_t st = ac.write_nbi(batch, const_cast<__gm__ void *>(dst), const_cast<__gm__ void *>(src),
                                          kvBlkBytes, group);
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
                    st = ac.write_nbi(batch, const_cast<__gm__ void *>(dst), const_cast<__gm__ void *>(src),
                                      kvBlkBytes, group);
                }
                if (st != 0) {
                    if (rank == 0) {
                        errState[0] = 0x200 + (blk & 0xFF) +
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
            if (rank == 0) {
                posted = failed ? 0 : total;
            }
            group.sync();
            errCode = errState[0];
            if (errCode == 0 && rank == 0) {
                statusSlot[0] = DSA_RMT_STAGE_QUEUE_OK;
                if (posted > 0) {
                    const int32_t ds = ac.drain(batch);
                    if (ds != 0) {
                        errCode = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                    }
                }
            }
        }
    }

    if (rank == 0) {
        if (errCode == 0) {
            statusSlot[0] = DSA_RMT_STAGE_COMMIT_OK;
            statusSlot[1] = coreBlks;  // 搬运作数 = 本核实际块数（补齐不含）
        }
        statusSlot[0] = (1ULL << 32) | (errCode & 0xFFFFFFFF);
        asc_threadfence();
    }
}

}  // namespace

extern "C" __global__ __vector__ __attribute__((aiv)) void dsa_scatter_rmt(uint64_t srcKv, uint64_t srcBlkList,
                                                       uint64_t dstBlkList, uint64_t rmtMultiChannels,
                                                       uint64_t rmtChannelIdx, uint64_t rmtKvAddr,
                                                       uint64_t status, uint32_t blkCnt, uint32_t blockSize,
                                                       uint32_t kvDim, uint32_t kvElemSize, uint32_t srcBlkNum,
                                                       uint32_t dstBlkNum)
{
    (void)rmtChannelIdx;  // 单段拓扑：每核恒一通道（多段路由为后续项）
    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreCount = GetBlockNum();
    const uint64_t blkCount = blkCnt;
    const uint64_t blksPerCore = blkCount / coreCount;
    const uint64_t tailCores = blkCount % coreCount;
    const uint64_t blkBegin =
        static_cast<uint64_t>(coreId) * blksPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t blkEnd = blkBegin + blksPerCore + (coreId < tailCores ? 1 : 0);

    __gm__ uint64_t *statusSlot = reinterpret_cast<__gm__ uint64_t *>(status + static_cast<uint64_t>(coreId) * 64);

    if (blkBegin >= blkEnd) {
        statusSlot[1] = 0;
        statusSlot[0] = 1ULL << 32;
        DsaRmtKernelEpilogue();
        return;
    }

    const __gm__ uint64_t *mcTbl = reinterpret_cast<const __gm__ uint64_t *>(rmtMultiChannels);
    const uint64_t channel = *reinterpret_cast<const __gm__ uint64_t *>(mcTbl[coreId]);
    const uint64_t kvBlkBytes = static_cast<uint64_t>(blockSize) * kvDim * kvElemSize;

    alignas(128) __ubuf__ uint64_t batchBuffer[32];
    alignas(16) __ubuf__ uint64_t errState[4];
    alignas(16) __ubuf__ uint64_t firstInv[DSA_SIMT_LANES];

    // ascendc 管线 dim3 版 asc_vf_call 被宏门控，直调 cce::async_invoke（同 gather；
    // 首参必须为 dim3 线程数 = 组宽）
    cce::async_invoke<DsaScatterRmtVf>(dim3(DSA_SIMT_LANES), statusSlot, srcKv,
                                       reinterpret_cast<const __gm__ int32_t *>(srcBlkList),
                                       reinterpret_cast<const __gm__ int32_t *>(dstBlkList),
                                       reinterpret_cast<const __gm__ int64_t *>(rmtKvAddr), channel, blkBegin,
                                       blkEnd, kvBlkBytes, srcBlkNum, dstBlkNum,
                                       reinterpret_cast<__ubuf__ uint8_t *>(batchBuffer), errState, firstInv);
    DsaRmtKernelEpilogue();
}
