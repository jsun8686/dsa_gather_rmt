/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 算子提交层实现：校验规则与 python 层 _validate 同源（dtype/对齐/正数项），
 * 内核内还有三层软校验兜底（见内核头注释）。
 */

#include "ops.h"

#include <cstring>
#include <stdexcept>
#include <string>

#include "common/dsa_rmt_types.h"
#include "op_launcher.h"

namespace dsa_rmt {

namespace {

void CheckCommon(uint32_t blockSize, uint32_t queryCount, uint32_t numRequests, uint32_t kvDim,
                 uint32_t kvElemSize)
{
    if (blockSize == 0 || queryCount == 0 || numRequests == 0) {
        throw std::runtime_error("dsa_gather_rmt: blockSize/queryCount/numRequests must be positive");
    }
    if ((blockSize & (blockSize - 1U)) != 0) {
        throw std::runtime_error("dsa_gather_rmt: blockSize must be a power of 2 (kernel shift addressing)");
    }
    if (kvDim == 0) {
        throw std::runtime_error("dsa_gather_rmt: kvDim must be positive");
    }
    if (kvElemSize == 0 || kvElemSize > 2) {
        throw std::runtime_error("dsa_gather_rmt: elem size must be 1 (int8) or 2 (fp16/bf16)");
    }
    if (kvDim * kvElemSize % 32 != 0) {
        throw std::runtime_error("dsa_gather_rmt: kv record bytes must be 32B aligned");
    }
}

}  // namespace

void GatherSubmit(uint64_t residentKv, uint64_t residentBlockTable, uint64_t hostBlockTable,
                  uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots,
                  uint64_t missMask, uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr,
                  uint64_t status, uint64_t workspace, uint64_t workspaceBytes, uint32_t numRequests,
                  uint32_t queryCount, uint32_t blockSize, uint32_t kvDim, uint32_t kvElemSize,
                  uint32_t hostPoolCapacity, uint32_t hostTableWidth, uint32_t residentTableWidth,
                  uint32_t hostBlkNum, uint32_t residentBlkNum, uint64_t stream, uint32_t blockDim,
                  uint32_t channelsPerCore)
{
    CheckCommon(blockSize, queryCount, numRequests, kvDim, kvElemSize);
    if (blockDim == 0) {
        throw std::runtime_error("dsa_gather_rmt: blockDim must be positive");
    }
    if (channelsPerCore == 0 || channelsPerCore > 8) {
        throw std::runtime_error("dsa_gather_rmt: channelsPerCore must be in [1,8], got " +
                                 std::to_string(channelsPerCore));
    }
    if (workspace == 0) {
        throw std::runtime_error("dsa_gather_rmt: workspace must be a valid device buffer (python 层池化分配)");
    }
    // 布局推导（与 python 定容公式同源）：ctx 区 + 清单
    const uint64_t minBytes = DSA_SIMT_CTX_BYTES + 1024 * DSA_SIMT_LIST_ENTRY_BYTES;
    if (workspaceBytes < minBytes) {
        throw std::runtime_error("dsa_gather_rmt: workspace_bytes too small, got " +
                                 std::to_string(workspaceBytes) + " need >= " + std::to_string(minBytes));
    }
    const uint64_t listEntries = (workspaceBytes - DSA_SIMT_CTX_BYTES) / DSA_SIMT_LIST_ENTRY_BYTES;
    DsaGatherRmtArgs args{};
    args.residentKv = residentKv;
    args.residentBlockTable = residentBlockTable;
    args.hostBlockTable = hostBlockTable;
    args.requestPoolIndices = requestPoolIndices;
    args.topkTokenPositions = topkTokenPositions;
    args.residentSlots = residentSlots;
    args.missMask = missMask;
    args.rmtMultiChannels = rmtMultiChannels;
    args.rmtChannelIdx = rmtChannelIdx;
    args.rmtKvAddr = rmtKvAddr;
    args.status = status;
    args.workspace = workspace;
    args.numRequests = numRequests;
    args.queryCount = queryCount;
    args.blockSize = blockSize;
    args.kvDim = kvDim;
    args.kvElemSize = kvElemSize;
    args.hostPoolCapacity = hostPoolCapacity;
    args.hostTableWidth = hostTableWidth;
    args.residentTableWidth = residentTableWidth;
    args.hostBlkNum = hostBlkNum;
    args.residentBlkNum = residentBlkNum;
    // ctx 预置（07 形态）：核间无关参数写入 workspace 头部（各核共享），VF 直读。
    // 可见性与表张量预置同源（host DMA 写 → lane 读，scatter/07 实证）；拷贝先于
    // launch 就位，图捕获依赖下方指纹短路（同内容跳过，见注释）。
    uint32_t bsShift = 0;
    while ((1ULL << bsShift) < static_cast<uint64_t>(blockSize)) {
        ++bsShift;
    }
    SimtGatherCtx ctx{};
    ctx.topk = topkTokenPositions;
    ctx.slots = residentSlots;
    ctx.mask = missMask;
    ctx.poolIdx = requestPoolIndices;
    ctx.hostTbl = hostBlockTable;
    ctx.resTbl = residentBlockTable;
    ctx.kvAddr = rmtKvAddr;
    ctx.residentKv = residentKv;
    ctx.kvRecBytes = static_cast<uint64_t>(kvDim) * kvElemSize;
    ctx.queryCount = queryCount;
    ctx.listEntries = listEntries;
    ctx.bsShift = bsShift;
    ctx.bsMask = blockSize - 1U;
    ctx.hostPoolCap = hostPoolCapacity;
    ctx.hostTblW = hostTableWidth;
    ctx.resTblW = residentTableWidth;
    ctx.hostBlkNum = hostBlkNum;
    ctx.resBlkNum = residentBlkNum;
    ctx.nChannels = channelsPerCore;  // Plan B：每核通道数（实体表平铺步长）
    // ctx 指纹短路：同内容重复提交（eager repeat/图捕获）跳过 H2D——同步拷贝不可被
    // 图捕获，捕获期提交必须命中短路。契约：图捕获前须有同内容 eager 提交（本仓
    // 测试流程 warmup 先行天然满足；冷捕获将得到显式报错而非静默错）。
    // 内容变更/换 workspace（含首提）即时重写；进程级缓存（GIL 单线程语义）。
    static SimtGatherCtx s_lastCtx{};
    static uint64_t s_lastWs = 0;
    static bool s_valid = false;
    if (!s_valid || s_lastWs != workspace || memcmp(&s_lastCtx, &ctx, sizeof(ctx)) != 0) {
        CopyH2D(workspace, &ctx, sizeof(ctx));
        s_lastCtx = ctx;
        s_lastWs = workspace;
        s_valid = true;
    }
    LaunchKernel(KernelId::GATHER, &args, sizeof(args), blockDim, stream);
}

void ScatterSubmit(uint64_t srcKv, uint64_t srcBlkList, uint64_t dstBlkList, uint64_t rmtMultiChannels,
                   uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t status, uint32_t blkCnt,
                   uint32_t blockSize, uint32_t kvDim, uint32_t kvElemSize, uint32_t srcBlkNum,
                   uint32_t dstBlkNum, uint64_t stream, uint32_t blockDim)
{
    if (blockSize == 0 || blkCnt == 0) {
        throw std::runtime_error("dsa_scatter_rmt: blockSize/blkCnt must be positive");
    }
    if (kvDim == 0) {
        throw std::runtime_error("dsa_scatter_rmt: kvDim must be positive");
    }
    if (kvElemSize == 0 || kvElemSize > 2) {
        throw std::runtime_error("dsa_scatter_rmt: elem size must be 1 (int8) or 2 (fp16/bf16)");
    }
    if (kvDim * kvElemSize % 32 != 0) {
        throw std::runtime_error("dsa_scatter_rmt: kv record bytes must be 32B aligned");
    }
    if (blockDim == 0) {
        throw std::runtime_error("dsa_scatter_rmt: blockDim must be positive");
    }
    ClearStatus(status, blockDim);  // 清陈旧 doneSeq（scatter 为图外一次性提交，memset 安全）
    DsaScatterRmtArgs args{};
    args.srcKv = srcKv;
    args.srcBlkList = srcBlkList;
    args.dstBlkList = dstBlkList;
    args.rmtMultiChannels = rmtMultiChannels;
    args.rmtChannelIdx = rmtChannelIdx;
    args.rmtKvAddr = rmtKvAddr;
    args.status = status;
    args.blkCnt = blkCnt;
    args.blockSize = blockSize;
    args.kvDim = kvDim;
    args.kvElemSize = kvElemSize;
    args.srcBlkNum = srcBlkNum;
    args.dstBlkNum = dstBlkNum;
    LaunchKernel(KernelId::SCATTER, &args, sizeof(args), blockDim, stream);
}

}  // namespace dsa_rmt
