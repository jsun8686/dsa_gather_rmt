/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_scatter_rmt：批量块写。将设备侧源物理块整块写入远端内存池目标块
 * （拷贝清单由调用方分配器给定：srcBlkList[i] → dstBlkList[i]），KV 与 RoPE
 * 双区同构搬运，与 dsa_gather_rmt 方向互为镜像（gather：远端→设备，scatter：
 * 设备→远端）。
 *
 * 寻址（两侧各一跳）：
 *   源（设备池）：src = srcKv + srcBlk * blockSize * kvRecBytes（rope 同构）；
 *   目标（远端池）：dst = rmtKvAddr[dstBlk]，所在段由 rmtChannelIdx[dstBlk]
 *   路由（get_handle_ref 的 channel_idx）。
 * 校验：srcBlk/dstBlk 非负且不越池；显式拷贝清单中的非法表项为调用方错误，
 * 报 0x1xx（[16:24]=1 源侧/2 目标侧，低 8 位块序低位），不静默丢写。
 * 搬运：asc::asccomm<UB_CTP> 批量 write_nbi，整块单 WQE（kv = BS×kvRecBytes、
 * rope = BS×ropeRecBytes，rope 区为空时只搬 kv），批量缓冲满 32 WQEBB
 * batch_commit，在途达 512 界护 Drain，收尾一次 Drain。
 * 多核：块区间按核均分（尾核 +1），每核一条 multi_channel_handle（独立
 * Jetty/SQ），核间零依赖。表入参可靠性（rmtMultiChannels 长度 = blockDim、
 * rmtChannelIdx ∈ [0, 段数)）由 host 层校验保证；越界由 impl get_handle_ref
 * 的 channel_idx >= channel_num 硬检查兜底。
 * 错误码：0x1xx=块表项非法、0x2xx=kv WQE 追加（低 8 位块序低位，[16:24]=通信
 * 库返回码）、0x3xx=rope WQE 追加、0x4xx=batch_commit、0x5xx=drain（[16:24]=
 * 通信库返回码）。状态页协议见 common/dsa_rmt_types.h。
 */

#include "kernel_common.h"

namespace {

constexpr uint32_t DSA_RMT_BATCH_BUF_SIZE = 2048; // WQE 准备缓冲（字节），须小于 SQ 容量（impl 默认
                                                  // jetty sqDepth=8192，WQEBB 口径更宽）；32B 对齐
constexpr uint32_t DSA_RMT_BATCH_WQEBB_LIMIT = DSA_RMT_BATCH_BUF_SIZE / 64; // 单批提交 WQEBB 上限
                                                  // （单 SGE 批量 WQE 恰 1 WQEBB，追加计数达限
                                                  // 即 batch_commit）
constexpr uint32_t DSA_RMT_BATCH_DRAIN_LIMIT = 512; // 已提交未 Drain 的在途 WQEBB 阈值：impl 契约
                                                  // "多批 commit 后一次 Drain 由调用方保证 SQ/CQ
                                                  // 不溢出"，拷贝清单长度无上界，触发即 Drain 界住
                                                  // 在途 ≤ 512+32

}  // namespace

// fatbin 纯设备编译（ascendc_fatbin_library）无 auto-gen 包装：host 层将参数结构体按字节
// memcpy 进参数块后 aclrtLaunchKernelWithHostArgs 下发，内核实参即参数块本身（不是指向
// 参数块的 GM 指针）。故入口签名与 DsaScatterRmtArgs 字段顺序/类型严格一致（尾置 reserved
// 不参与签名），体内重组为结构体后使用。
extern "C" __global__ __aicore__ void dsa_scatter_rmt(uint64_t srcKv, uint64_t srcRope,
                                                      uint64_t srcBlkList, uint64_t dstBlkList,
                                                      uint64_t rmtMultiChannels, uint64_t rmtChannelIdx,
                                                      uint64_t rmtKvAddr, uint64_t rmtRopeAddr,
                                                      uint64_t status, uint32_t blkCnt, uint32_t blockSize,
                                                      uint32_t kvDim, uint32_t ropeDim, uint32_t kvElemSize,
                                                      uint32_t ropeElemSize, uint32_t srcBlkNum,
                                                      uint32_t dstBlkNum)
{
    DsaScatterRmtArgs argsStorage{};
    argsStorage.srcKv = srcKv;
    argsStorage.srcRope = srcRope;
    argsStorage.srcBlkList = srcBlkList;
    argsStorage.dstBlkList = dstBlkList;
    argsStorage.rmtMultiChannels = rmtMultiChannels;
    argsStorage.rmtChannelIdx = rmtChannelIdx;
    argsStorage.rmtKvAddr = rmtKvAddr;
    argsStorage.rmtRopeAddr = rmtRopeAddr;
    argsStorage.status = status;
    argsStorage.blkCnt = blkCnt;
    argsStorage.blockSize = blockSize;
    argsStorage.kvDim = kvDim;
    argsStorage.ropeDim = ropeDim;
    argsStorage.kvElemSize = kvElemSize;
    argsStorage.ropeElemSize = ropeElemSize;
    argsStorage.srcBlkNum = srcBlkNum;
    argsStorage.dstBlkNum = dstBlkNum;
    const DsaScatterRmtArgs *args = &argsStorage;

    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreCount = GetBlockNum();
    DsaRmtStatusWriter w;
    // 每核独占 64B 状态槽（整页 64B 刷出不跨槽）：状态槽区 = blockDim
    DsaRmtStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);

    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->rmtMultiChannels);
    __gm__ int32_t *srcBlkTbl = reinterpret_cast<__gm__ int32_t *>(args->srcBlkList);
    __gm__ int32_t *dstBlkTbl = reinterpret_cast<__gm__ int32_t *>(args->dstBlkList);
    __gm__ int64_t *chIdxTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtChannelIdx);
    __gm__ int64_t *kvAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtKvAddr);
    __gm__ int64_t *ropeAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtRopeAddr);

    // 块区间按核均分（尾核 +1；与 gather 的 pair 均分同一分法），核间零依赖
    const uint64_t blkCount = args->blkCnt;
    const uint64_t blksPerCore = blkCount / coreCount;
    const uint64_t tailCores = blkCount % coreCount;
    const uint64_t coreBlks = blksPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t blkBegin = static_cast<uint64_t>(coreId) * blksPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t blkEnd = blkBegin + coreBlks;

    if (blkBegin >= blkEnd) {  // 无块归属：不触碰句柄直接成功收尾（免空批建 handle）
        DsaRmtStatusSet(w, 1, 0);
        DsaRmtStatusFinish(w, 0);
        DsaRmtKernelEpilogue();
        return;
    }

    // 每核一条 multi_channel_handle（独立 Jetty/SQ）；get_handle_ref 的 channel_idx =
    // 目标块所在段号。批量接口无需 asccomm_init。
    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[DSA_RMT_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, DSA_RMT_BATCH_BUF_SIZE);

    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t ropeRecBytes = static_cast<uint64_t>(args->ropeDim) * args->ropeElemSize;
    const uint64_t kvBlkBytes = static_cast<uint64_t>(args->blockSize) * kvRecBytes;
    const uint64_t ropeBlkBytes = static_cast<uint64_t>(args->blockSize) * ropeRecBytes;
    __gm__ uint8_t *srcKvGm = reinterpret_cast<__gm__ uint8_t *>(args->srcKv);
    __gm__ uint8_t *srcRopeGm = reinterpret_cast<__gm__ uint8_t *>(args->srcRope);

    uint32_t pending = 0;
    uint32_t committed = 0;  // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain，防 SQ/CQ 溢出）
    uint64_t moved = 0;
    for (uint64_t i = blkBegin; i < blkEnd; ++i) {
        const int32_t srcBlk = srcBlkTbl[i];
        const int32_t dstBlk = dstBlkTbl[i];
        if (srcBlk < 0 || static_cast<uint32_t>(srcBlk) >= args->srcBlkNum) {
            DsaRmtStatusFinish(w, 0x100 + (i & 0xFF) + (1ULL << 16));
            DsaRmtKernelEpilogue();
            return;
        }
        if (dstBlk < 0 || static_cast<uint32_t>(dstBlk) >= args->dstBlkNum) {
            DsaRmtStatusFinish(w, 0x100 + (i & 0xFF) + (2ULL << 16));
            DsaRmtKernelEpilogue();
            return;
        }
        const uint32_t channelIdx = static_cast<uint32_t>(chIdxTbl[dstBlk]);  // 值域由 host 校验保证

        // kv：整块单 WQE（get_handle_ref 选段 + 远端注册区解析）
        GM_ADDR srcKv = reinterpret_cast<GM_ADDR>(
            srcKvGm + static_cast<uint64_t>(srcBlk) * kvBlkBytes);
        GM_ADDR dstKv = reinterpret_cast<GM_ADDR>(kvAddrTbl[dstBlk]);
        auto &kvRef = asccomm.get_handle_ref(bh, channelIdx, dstKv);
        int32_t ret = asccomm.write_nbi(kvRef, dstKv, srcKv, static_cast<uint32_t>(kvBlkBytes));
        if (ret != asc::HCOMM_SUCCESS) {
            DsaRmtStatusFinish(w, 0x200 + (i & 0xFF) + (static_cast<uint64_t>(ret) << 16));
            DsaRmtKernelEpilogue();
            return;
        }
        moved++;
        if (++pending == DSA_RMT_BATCH_WQEBB_LIMIT) {
            ret = asccomm.batch_commit(bh);
            if (ret != asc::HCOMM_SUCCESS) {
                DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                DsaRmtKernelEpilogue();
                return;
            }
            pending = 0;
            committed += DSA_RMT_BATCH_WQEBB_LIMIT;
            if (committed >= DSA_RMT_BATCH_DRAIN_LIMIT) {  // 在途界护（此时 preSqCnt==0，
                // 满足 Drain 前置；清单长度无上界，达阈值即 Drain）
                ret = asccomm.drain(bh);
                if (ret != asc::HCOMM_SUCCESS) {
                    DsaRmtStatusFinish(w, 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                    DsaRmtKernelEpilogue();
                    return;
                }
                committed = 0;
            }
        }
        if (ropeBlkBytes > 0) {  // rope 与 kv 同流同 handle（单流提交，无分相）
            GM_ADDR srcRope = reinterpret_cast<GM_ADDR>(
                srcRopeGm + static_cast<uint64_t>(srcBlk) * ropeBlkBytes);
            GM_ADDR dstRope = reinterpret_cast<GM_ADDR>(ropeAddrTbl[dstBlk]);
            auto &ropeRef = asccomm.get_handle_ref(bh, channelIdx, dstRope);
            ret = asccomm.write_nbi(ropeRef, dstRope, srcRope, static_cast<uint32_t>(ropeBlkBytes));
            if (ret != asc::HCOMM_SUCCESS) {
                DsaRmtStatusFinish(w, 0x300 + (i & 0xFF) + (static_cast<uint64_t>(ret) << 16));
                DsaRmtKernelEpilogue();
                return;
            }
            if (++pending == DSA_RMT_BATCH_WQEBB_LIMIT) {
                ret = asccomm.batch_commit(bh);
                if (ret != asc::HCOMM_SUCCESS) {
                    DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                    DsaRmtKernelEpilogue();
                    return;
                }
                pending = 0;
                committed += DSA_RMT_BATCH_WQEBB_LIMIT;
                if (committed >= DSA_RMT_BATCH_DRAIN_LIMIT) {
                    ret = asccomm.drain(bh);
                    if (ret != asc::HCOMM_SUCCESS) {
                        DsaRmtStatusFinish(w, 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                        DsaRmtKernelEpilogue();
                        return;
                    }
                    committed = 0;
                }
            }
        }
    }
    DsaRmtStatusSet(w, 0, DSA_RMT_STAGE_QUEUE_OK);

    if (pending > 0) {  // 末批提交（Drain 要求 preSqCnt==0）
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            DsaRmtKernelEpilogue();
            return;
        }
    }
    DsaRmtStatusSet(w, 0, DSA_RMT_STAGE_COMMIT_OK);
    int32_t ret = moved > 0 ? asccomm.drain(bh) : asc::HCOMM_SUCCESS;  // 无块归属本核时无需等待
    DsaRmtStatusSet(w, 1, moved);  // word1 = 本核搬运块数
    DsaRmtStatusFinish(w, ret == asc::HCOMM_SUCCESS ? 0 : 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
    DsaRmtKernelEpilogue();
}
