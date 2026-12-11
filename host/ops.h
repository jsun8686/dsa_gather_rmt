/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 算子提交层：参数硬校验 + 状态槽清零 + launch。纯提交（无内部同步/读回，
 * 图捕获安全）；状态槽由调用方管理（python 层池化）。
 */

#ifndef DSA_RMT_OPS_H
#define DSA_RMT_OPS_H

#include <cstdint>

namespace dsa_rmt {

// dsa_gather_rmt 提交（校验失败抛 std::runtime_error；返回传入的 status 基址）
void GatherSubmit(uint64_t residentKv, uint64_t residentRope, uint64_t residentBlockTable,
                  uint64_t hostBlockTable, uint64_t requestPoolIndices, uint64_t topkTokenPositions,
                  uint64_t residentSlots, uint64_t missMask, uint64_t rmtMultiChannels,
                  uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t rmtRopeAddr, uint64_t status,
                  uint32_t numRequests, uint32_t queryCount, uint32_t blockSize, uint32_t kvDim,
                  uint32_t ropeDim, uint32_t kvElemSize, uint32_t ropeElemSize, uint32_t hostPoolCapacity,
                  uint32_t hostTableWidth, uint32_t residentTableWidth, uint32_t hostBlkNum,
                  uint32_t residentBlkNum, uint64_t stream, uint32_t blockDim);

// dsa_scatter_rmt 提交（块表驱动：srcBlkList[i] → dstBlkList[i] 整块写入）
void ScatterSubmit(uint64_t srcKv, uint64_t srcRope, uint64_t srcBlkList, uint64_t dstBlkList,
                   uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr,
                   uint64_t rmtRopeAddr, uint64_t status, uint32_t blkCnt, uint32_t blockSize,
                   uint32_t kvDim, uint32_t ropeDim, uint32_t kvElemSize, uint32_t ropeElemSize,
                   uint32_t srcBlkNum, uint32_t dstBlkNum, uint64_t stream, uint32_t blockDim);

}  // namespace dsa_rmt

#endif  // DSA_RMT_OPS_H
