/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 算子提交层实现：校验规则与 python 层 _validate 同源（dtype/对齐/正数项），
 * 内核内还有三层软校验兜底（见内核头注释）。
 */

#include "ops.h"

#include <stdexcept>
#include <string>

#include "common/dsa_rmt_types.h"
#include "op_launcher.h"

namespace dsa_rmt {

namespace {

void CheckCommon(uint32_t blockSize, uint32_t queryCount, uint32_t numRequests, uint32_t kvDim, uint32_t ropeDim,
                 uint32_t kvElemSize, uint32_t ropeElemSize)
{
    if (blockSize == 0 || queryCount == 0 || numRequests == 0) {
        throw std::runtime_error("dsa_gather_rmt: blockSize/queryCount/numRequests must be positive");
    }
    if (kvDim == 0 || ropeDim == 0) {
        throw std::runtime_error("dsa_gather_rmt: kvDim/ropeDim must be positive");
    }
    if (kvElemSize == 0 || ropeElemSize == 0 || kvElemSize > 2 || ropeElemSize > 2) {
        throw std::runtime_error("dsa_gather_rmt: elem size must be 1 (int8) or 2 (fp16/bf16)");
    }
    if (kvDim * kvElemSize % 32 != 0 || ropeDim * ropeElemSize % 32 != 0) {
        throw std::runtime_error("dsa_gather_rmt: kv/rope record bytes must be 32B aligned");
    }
}

}  // namespace

void GatherSubmit(uint64_t residentKv, uint64_t residentRope, uint64_t residentBlockTable,
                  uint64_t hostBlockTable, uint64_t requestPoolIndices, uint64_t topkTokenPositions,
                  uint64_t residentSlots, uint64_t missMask, uint64_t rmtMultiChannels,
                  uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t rmtRopeAddr, uint64_t status,
                  uint32_t numRequests, uint32_t queryCount, uint32_t blockSize, uint32_t kvDim,
                  uint32_t ropeDim, uint32_t kvElemSize, uint32_t ropeElemSize, uint32_t hostPoolCapacity,
                  uint32_t hostTableWidth, uint32_t residentTableWidth, uint32_t hostBlkNum,
                  uint32_t residentBlkNum, uint64_t stream, uint32_t blockDim)
{
    CheckCommon(blockSize, queryCount, numRequests, kvDim, ropeDim, kvElemSize, ropeElemSize);
    if (blockDim == 0) {
        throw std::runtime_error("dsa_gather_rmt: blockDim must be positive");
    }
    DsaGatherRmtArgs args{};
    args.residentKv = residentKv;
    args.residentRope = residentRope;
    args.residentBlockTable = residentBlockTable;
    args.hostBlockTable = hostBlockTable;
    args.requestPoolIndices = requestPoolIndices;
    args.topkTokenPositions = topkTokenPositions;
    args.residentSlots = residentSlots;
    args.missMask = missMask;
    args.rmtMultiChannels = rmtMultiChannels;
    args.rmtChannelIdx = rmtChannelIdx;
    args.rmtKvAddr = rmtKvAddr;
    args.rmtRopeAddr = rmtRopeAddr;
    args.status = status;
    args.numRequests = numRequests;
    args.queryCount = queryCount;
    args.blockSize = blockSize;
    args.kvDim = kvDim;
    args.ropeDim = ropeDim;
    args.kvElemSize = kvElemSize;
    args.ropeElemSize = ropeElemSize;
    args.hostPoolCapacity = hostPoolCapacity;
    args.hostTableWidth = hostTableWidth;
    args.residentTableWidth = residentTableWidth;
    args.hostBlkNum = hostBlkNum;
    args.residentBlkNum = residentBlkNum;
    LaunchKernel(KernelId::GATHER, &args, sizeof(args), blockDim, stream);
}

void ScatterSubmit(uint64_t srcKv, uint64_t srcRope, uint64_t srcBlkList, uint64_t dstBlkList,
                   uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr,
                   uint64_t rmtRopeAddr, uint64_t status, uint32_t blkCnt, uint32_t blockSize,
                   uint32_t kvDim, uint32_t ropeDim, uint32_t kvElemSize, uint32_t ropeElemSize,
                   uint32_t srcBlkNum, uint32_t dstBlkNum, uint64_t stream, uint32_t blockDim)
{
    if (blockSize == 0 || blkCnt == 0) {
        throw std::runtime_error("dsa_scatter_rmt: blockSize/blkCnt must be positive");
    }
    if (kvDim == 0 || ropeDim == 0) {
        throw std::runtime_error("dsa_scatter_rmt: kvDim/ropeDim must be positive");
    }
    if (kvElemSize == 0 || ropeElemSize == 0 || kvElemSize > 2 || ropeElemSize > 2) {
        throw std::runtime_error("dsa_scatter_rmt: elem size must be 1 (int8) or 2 (fp16/bf16)");
    }
    if (kvDim * kvElemSize % 32 != 0 || ropeDim * ropeElemSize % 32 != 0) {
        throw std::runtime_error("dsa_scatter_rmt: kv/rope record bytes must be 32B aligned");
    }
    if (blockDim == 0) {
        throw std::runtime_error("dsa_scatter_rmt: blockDim must be positive");
    }
    ClearStatus(status, blockDim);  // 清陈旧 doneSeq（scatter 为图外一次性提交，memset 安全）
    DsaScatterRmtArgs args{};
    args.srcKv = srcKv;
    args.srcRope = srcRope;
    args.srcBlkList = srcBlkList;
    args.dstBlkList = dstBlkList;
    args.rmtMultiChannels = rmtMultiChannels;
    args.rmtChannelIdx = rmtChannelIdx;
    args.rmtKvAddr = rmtKvAddr;
    args.rmtRopeAddr = rmtRopeAddr;
    args.status = status;
    args.blkCnt = blkCnt;
    args.blockSize = blockSize;
    args.kvDim = kvDim;
    args.ropeDim = ropeDim;
    args.kvElemSize = kvElemSize;
    args.ropeElemSize = ropeElemSize;
    args.srcBlkNum = srcBlkNum;
    args.dstBlkNum = dstBlkNum;
    LaunchKernel(KernelId::SCATTER, &args, sizeof(args), blockDim, stream);
}

}  // namespace dsa_rmt
