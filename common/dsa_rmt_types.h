/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 算子参数 ABI：host（ext/host 层）与 AIV 内核共用，布局两端一致，勿改字段顺序。
 *
 * launch 约定（HostArgs 显式链）：args buffer = 结构体（8B 对齐补零）
 * + 8B 尾槽（值 = 8B device buffer 地址——fatbin 工具链为每个 kernel 恒追加的
 * 隐藏参数；不对齐放置会被内核按对齐 ABI 读成垃圾地址）。
 *
 * 状态页协议（每核独占 64B 槽，statusGm + blockIdx*64）：
 *   非终态：word0 低 32 位 = 阶段码（E2/E3/E4），高 32 位 = 0（host 继续轮询）；
 *   终态：  word0 = (doneSeq=1 << 32) | errCode；
 *   word1   = 搬运作数（gather=record 数 / scatter=行数），终态后有效。
 *
 * 错误码分段：0x1xx=块表项非法（scatter；[16:24]=1 源侧/2 目标侧）、
 * 0x2xx/0x3xx=WQE 追加（[16:24]=通信库返回码）、0x4xx=batch_commit、
 * 0x5xx=drain（[16:24]=通信库返回码）。
 */

#ifndef DSA_RMT_TYPES_H
#define DSA_RMT_TYPES_H

#include <cstdint>

// ── dsa_scatter_rmt（批量写）：块表驱动 ────────────────────────────────
// 将设备侧源物理块整块写入远端内存池目标块（拷贝清单由调用方分配器给定，
// srcBlkList[i] → dstBlkList[i]，每块 kv/rope 双区各一条 WQE）。
// 源寻址一跳（源池 + 块号），目标寻址一跳（rmtKvAddr[dstBlk]，
// 所在段由 rmtChannelIdx[dstBlk] 路由）。
struct DsaScatterRmtArgs {
    uint64_t srcKv;            // [P_src, BS, 1, kvDim] 源 KV 物理块池
    uint64_t srcRope;          // [P_src, BS, 1, ropeDim] 源 RoPE 物理块池
    uint64_t srcBlkList;       // [N] int32 源物理块表
    uint64_t dstBlkList;       // [N] int32 目标物理块表
    uint64_t rmtMultiChannels; // [blockDim] int64 每核 multi_channel_handle
    uint64_t rmtChannelIdx;    // [P_dst] int64 目标块→段号（channel_idx）
    uint64_t rmtKvAddr;        // [P_dst] int64 目标块→远端 kv 区基址
    uint64_t rmtRopeAddr;      // [P_dst] int64 目标块→远端 rope 区基址
    uint64_t status;           // 每核 64B 槽（status + blockIdx*64）
    uint32_t blkCnt;           // 拷贝清单长度（N）
    uint32_t blockSize;        // 物理 block token 数
    uint32_t kvDim;            // KV record 元素数
    uint32_t ropeDim;          // RoPE record 元素数
    uint32_t kvElemSize;       // KV 元素字节（1=int8 / 2=fp16）
    uint32_t ropeElemSize;     // RoPE 元素字节
    uint32_t srcBlkNum;        // 源物理块数（越界防御）
    uint32_t dstBlkNum;        // 目标物理块数（越界防御）
    uint32_t reserved;
};

// ── dsa_gather_rmt（批量读）：miss 记录回源，表驱动双区（kv/rope）───────
// miss_mask 唯一闸门 + pool_entry 两跳源寻址 + slot 一跳目标寻址
// + 三层校验（索引非负/逻辑块不越表宽/物理块不越池）。
struct DsaGatherRmtArgs {
    uint64_t residentKv;         // [P_dst, BS, 1, kvDim] 目标 KV 物理块池（原地写）
    uint64_t residentRope;       // [P_dst, BS, 1, ropeDim] 目标 RoPE 物理块池
    uint64_t residentBlockTable; // [numReq, W_dst] int32 batch 行→目标物理块
    uint64_t hostBlockTable;     // [poolCap, W_src] int32 池行→源物理块（远端页表）
    uint64_t requestPoolIndices; // [numReq] int32 batch 行→稳定池行（两跳桥）
    uint64_t topkTokenPositions; // [numReq, queryCount] int32 源 token 位置
    uint64_t residentSlots;      // [numReq, queryCount] int32 目标 slot
    uint64_t missMask;           // [numReq, queryCount] int32 搬运开关（1=搬）
    uint64_t rmtMultiChannels;   // [nCore] int64 每核 multi_channel_handle
    uint64_t rmtChannelIdx;      // [P_src] int64 源物理块→段号（channel_idx）
    uint64_t rmtKvAddr;          // [P_src] int64 源物理块→远端 kv 区基址
    uint64_t rmtRopeAddr;        // [P_src] int64 源物理块→远端 rope 区基址
    uint64_t status;             // 每核 64B 槽（status + blockIdx*64）
    uint32_t numRequests;        // batch 行数
    uint32_t queryCount;         // 每请求 topk 槽位宽（pair_count = numReq*queryCount）
    uint32_t blockSize;          // 物理 block token 数
    uint32_t kvDim;              // KV record 元素数
    uint32_t ropeDim;            // RoPE record 元素数
    uint32_t kvElemSize;         // KV 元素字节（1=int8 / 2=fp16）
    uint32_t ropeElemSize;       // RoPE 元素字节
    uint32_t hostPoolCapacity;   // 池行数（hostBlockTable dim0）
    uint32_t hostTableWidth;     // 源页表宽（W_src）
    uint32_t residentTableWidth; // 目标页表宽（W_dst）
    uint32_t hostBlkNum;         // 源物理块数（越界防御）
    uint32_t residentBlkNum;     // 目标物理块数（越界防御）
    uint32_t reserved;
};

#endif  // DSA_RMT_TYPES_H
