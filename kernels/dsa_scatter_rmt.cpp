/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 */

#include "kernel_common.h"

namespace {

constexpr uint32_t DSA_RMT_BATCH_BUF_SIZE = 2048;
constexpr uint32_t DSA_RMT_BATCH_WQEBB_LIMIT = DSA_RMT_BATCH_BUF_SIZE / 64;
constexpr uint32_t DSA_RMT_BATCH_DRAIN_LIMIT = 512;

}

extern "C" __global__ __aicore__ void dsa_scatter_rmt(uint64_t srcKv, uint64_t srcBlkList,
                                                      uint64_t dstBlkList, uint64_t rmtMultiChannels,
                                                      uint64_t rmtChannelIdx, uint64_t rmtKvAddr,
                                                      uint64_t status, uint32_t blkCnt, uint32_t blockSize,
                                                      uint32_t kvDim, uint32_t kvElemSize, uint32_t srcBlkNum,
                                                      uint32_t dstBlkNum)
{
    DsaScatterRmtArgs argsStorage{};
    argsStorage.srcKv = srcKv;
    argsStorage.srcBlkList = srcBlkList;
    argsStorage.dstBlkList = dstBlkList;
    argsStorage.rmtMultiChannels = rmtMultiChannels;
    argsStorage.rmtChannelIdx = rmtChannelIdx;
    argsStorage.rmtKvAddr = rmtKvAddr;
    argsStorage.status = status;
    argsStorage.blkCnt = blkCnt;
    argsStorage.blockSize = blockSize;
    argsStorage.kvDim = kvDim;
    argsStorage.kvElemSize = kvElemSize;
    argsStorage.srcBlkNum = srcBlkNum;
    argsStorage.dstBlkNum = dstBlkNum;
    const DsaScatterRmtArgs *args = &argsStorage;

    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreCount = GetBlockNum();
    DsaRmtStatusWriter w;
    DsaRmtStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);

    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->rmtMultiChannels);
    __gm__ int32_t *srcBlkTbl = reinterpret_cast<__gm__ int32_t *>(args->srcBlkList);
    __gm__ int32_t *dstBlkTbl = reinterpret_cast<__gm__ int32_t *>(args->dstBlkList);
    __gm__ int64_t *chIdxTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtChannelIdx);
    __gm__ int64_t *kvAddrTbl = reinterpret_cast<__gm__ int64_t *>(args->rmtKvAddr);

    const uint64_t blkCount = args->blkCnt;
    const uint64_t blksPerCore = blkCount / coreCount;
    const uint64_t tailCores = blkCount % coreCount;
    const uint64_t coreBlks = blksPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t blkBegin = static_cast<uint64_t>(coreId) * blksPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t blkEnd = blkBegin + coreBlks;

    if (blkBegin >= blkEnd) {
        DsaRmtStatusSet(w, 1, 0);
        DsaRmtStatusFinish(w, 0);
        DsaRmtKernelEpilogue();
        return;
    }

    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[DSA_RMT_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, DSA_RMT_BATCH_BUF_SIZE);

    const uint64_t kvRecBytes = static_cast<uint64_t>(args->kvDim) * args->kvElemSize;
    const uint64_t kvBlkBytes = static_cast<uint64_t>(args->blockSize) * kvRecBytes;
    __gm__ uint8_t *srcKvGm = reinterpret_cast<__gm__ uint8_t *>(args->srcKv);

    uint32_t pending = 0;
    uint32_t committed = 0;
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
        const uint32_t channelIdx = static_cast<uint32_t>(chIdxTbl[dstBlk]);

        GM_ADDR srcKv = reinterpret_cast<GM_ADDR>(srcKvGm + static_cast<uint64_t>(srcBlk) * kvBlkBytes);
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
    DsaRmtStatusSet(w, 0, DSA_RMT_STAGE_QUEUE_OK);

    if (pending > 0) {
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            DsaRmtKernelEpilogue();
            return;
        }
    }
    DsaRmtStatusSet(w, 0, DSA_RMT_STAGE_COMMIT_OK);
    int32_t ret = moved > 0 ? asccomm.drain(bh) : asc::HCOMM_SUCCESS;
    DsaRmtStatusSet(w, 1, moved);
    DsaRmtStatusFinish(w, ret == asc::HCOMM_SUCCESS ? 0 : 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
    DsaRmtKernelEpilogue();
}
