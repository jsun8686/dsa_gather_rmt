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
 *   非终态：word0 低 32 位 = 阶段码（E1 入口活性回声/E2/E3/E4），高 32 位 = 0
 *   （host 继续轮询；E1 为诊断瞬态，正常流程被 VF 的 E2 覆盖）；
 *   终态：  word0 = (doneSeq=1 << 32) | errCode；
 *   word1   = 搬运作数（gather=record 数 / scatter=行数），终态后有效。
 *
 * 错误码分段：0x1xx=块表项非法（scatter；[16:24]=1 源侧/2 目标侧）、
 * 0x2xx=WQE 追加（[16:24]=通信库返回码；gather 低位=波内块序）、0x4xx=batch_commit、
 * 0x5xx=drain（[16:24]=通信库返回码）。SIMT 组批失败为组一致。
 */

#ifndef DSA_RMT_TYPES_H
#define DSA_RMT_TYPES_H

#include <cstdint>

// ── dsa_scatter_rmt（批量写）：块表驱动 ────────────────────────────────
// 将设备侧源物理块整块写入远端内存池目标块（拷贝清单由调用方分配器给定，
// srcBlkList[i] → dstBlkList[i]，每块一条 WQE）。rope 数据融入 kv buffer：
// 单 token 记录 = kv‖rope 拼接的连续字节串，单记录单区布局。
// 源寻址一跳（源池 + 块号），目标寻址一跳（rmtKvAddr[dstBlk]，
// 所在段由 rmtChannelIdx[dstBlk] 路由）。
struct DsaScatterRmtArgs {
    uint64_t srcKv;            // [P_src, BS, 1, kvDim] 源 KV 物理块池（含融入的 rope 拼接段）
    uint64_t srcBlkList;       // [N] int32 源物理块表
    uint64_t dstBlkList;       // [N] int32 目标物理块表
    uint64_t rmtMultiChannels; // [blockDim] int64 每核 multi_channel_handle
    uint64_t rmtChannelIdx;    // [P_dst] int64 目标块→段号（channel_idx）
    uint64_t rmtKvAddr;        // [P_dst] int64 目标块→远端 kv 区基址（rope 融入）
    uint64_t status;           // 每核 64B 槽（status + blockIdx*64）
    uint32_t blkCnt;           // 拷贝清单长度（N）
    uint32_t blockSize;        // 物理 block token 数
    uint32_t kvDim;            // KV record 元素数（kv 在前、rope 拼接在后的整条记录）
    uint32_t kvElemSize;       // KV 元素字节（1=int8 / 2=fp16/bf16）
    uint32_t srcBlkNum;        // 源物理块数（越界防御）
    uint32_t dstBlkNum;        // 目标物理块数（越界防御）
    uint32_t reserved;
};

// ── dsa_gather_rmt（批量读）：miss 记录回源，表驱动单记录（rope 融入 kv buffer）──
// miss_mask 唯一闸门 + pool_entry 两跳源寻址 + slot 一跳目标寻址
// + 三层校验（索引非负/逻辑块不越表宽/物理块不越池）。
// SIMT 块拉取执行：workspace 为解析工作区（GM），布局口径见上方
// DSA_SIMT_* 常量（python 端按 pair 数与整块字节数定容分配）。
struct DsaGatherRmtArgs {
    uint64_t residentKv;         // [P_dst, BS, 1, kvDim] 目标 KV 物理块池（原地写，rope 融入）
    uint64_t residentBlockTable; // [numReq, W_dst] int32 batch 行→目标物理块
    uint64_t hostBlockTable;     // [poolCap, W_src] int32 池行→源物理块（远端页表）
    uint64_t requestPoolIndices; // [numReq] int32 batch 行→稳定池行（两跳桥）
    uint64_t topkTokenPositions; // [numReq, queryCount] int32 源 token 位置
    uint64_t residentSlots;      // [numReq, queryCount] int32 目标 slot
    uint64_t missMask;           // [numReq, queryCount] int32 搬运开关（1=搬）
    uint64_t rmtMultiChannels;   // [nCore] int64 每核 multi_channel_handle
    uint64_t rmtChannelIdx;      // [P_src] int64 源物理块→段号（channel_idx）
    uint64_t rmtKvAddr;          // [P_src] int64 源物理块→远端 kv 区基址（rope 融入）
    uint64_t status;             // 每核 64B 槽（status + blockIdx*64）
    uint64_t workspace;          // [blockDim][786944B] 解析工作区（SIMT 组批，定容逐 chunk 复用）
    uint32_t numRequests;        // batch 行数
    uint32_t queryCount;         // 每请求 topk 槽位宽（pair_count = numReq*queryCount）
    uint32_t blockSize;          // 物理 block token 数
    uint32_t kvDim;              // KV record 元素数（kv 在前、rope 拼接在后的整条记录）
    uint32_t kvElemSize;         // KV 元素字节（1=int8 / 2=fp16/bf16）
    uint32_t hostPoolCapacity;   // 池行数（hostBlockTable dim0）
    uint32_t hostTableWidth;     // 源页表宽（W_src）
    uint32_t residentTableWidth; // 目标页表宽（W_dst）
    uint32_t hostBlkNum;         // 源物理块数（越界防御）
    uint32_t residentBlkNum;     // 目标物理块数（越界防御）
    uint32_t reserved;
};

// ── dsa_gather_rmt SIMT 波次布局常量（python/host/kernel 三端一致） ──────
// workspace slice = ctx 区 + 清单（listEntries × 24B）+ staging 环（2 半区 × 32 槽
// × 整块字节）；python 按 pair 数与整块字节数定容分配（按需增长重分配，ctx
// 指纹机制处理地址变更）。多 chunk（pair 数超清单上限）时池按 chunk 重拉。
constexpr uint64_t DSA_SIMT_CTX_BYTES = 256;        // slice 头部 ctx 区（core0 共享）
constexpr uint64_t DSA_SIMT_LIST_ENTRY_BYTES = 24;  // 清单条目 {dst, blkOff, pairLen}
constexpr uint32_t DSA_SIMT_WAVE_SLOTS = 32;        // 每波块数（= 波次子组宽 warp）
constexpr uint32_t DSA_SIMT_RING_WAVES = 2;         // staging 环半区数（串行用 1 备 1，重叠预留）

// ── dsa_gather_rmt SIMT ctx（07 形态：host 预置 GM 结构体，VF 直读）──────
// 提交时由 host 写入 workspace 头部（workspace+0，各核共享，≤256B 区）。
// 仅收核间无关字段（表指针 + 几何标量，与表张量预置同源同可见性：
// host DMA 写 → lane 读，scatter/07 均实证）；每核量（pair 区间、通道、
// 状态槽）由入口解析后直传 VF。入口不写 GM（"入口 scalar store → VF
// lane 读"无管线先例，实测不可见——gather 崩溃根因，勿回退此形态）。
struct SimtGatherCtx {
    uint64_t topk;            // [numReq*queryCount] int32 源 token 位置
    uint64_t slots;           // [numReq*queryCount] int32 目标 slot
    uint64_t mask;            // [numReq*queryCount] int32 搬运开关（1=搬）
    uint64_t poolIdx;         // [numReq] int32 batch 行→稳定池行
    uint64_t hostTbl;         // [poolCap*W_src] int32 池行→源物理块
    uint64_t resTbl;          // [numReq*W_dst] int32 batch 行→目标物理块
    uint64_t kvAddr;          // [P_src] int64 源物理块→远端 kv 基址
    uint64_t residentKv;      // 本端目标物理块池基址
    uint64_t kvRecBytes;      // 单记录字节
    uint64_t queryCount;      // 每请求槽位宽
    uint64_t listEntries;     // 工作清单条目容量（=每 chunk pair 上限；由 workspace 尺寸推导）
    uint32_t bsShift;         // blockSize 移位几何（host 层校验 2 的幂）
    uint32_t bsMask;
    uint32_t hostPoolCap;     // 池行数
    uint32_t hostTblW;        // 源页表宽
    uint32_t resTblW;         // 目标页表宽
    uint32_t hostBlkNum;      // 源物理块数（=块波次总数）
    uint32_t resBlkNum;       // 目标物理块数
    uint32_t reserved;        // 8B 对齐补齐
};

#endif  // DSA_RMT_TYPES_H
