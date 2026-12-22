/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * AIV-Direct 向量解析链微基准（resolve_vec）host/kernel 共用定义。
 *
 * 目的：测 C = 每命中记录的解析链耗时（MTE2 装载 → V 过滤/压紧 → V 偏移 →
 * GatherDataCopy 表收集 → V WQE 构造 → MTE3 出货），判决形态乙计算段
 * 合格性（C ≤ 26.3ns/条 = 引擎速率，38M/s 参照）。
 *
 * 链语义忠实复刻 dsa_gather_rmt_simt.cpp 的 DsaSimtResolveHit + WQE 构造：
 *   token/slot：miss 闸门（bench 中 miss 仅编码于 token<0，见 kernel 注释的保真声明）
 *   srcLogical = token >> bsShift；srcOff = token & (bs-1)
 *   srcBlk = hostTbl[srcLogical]（随机 int32 行收集）；src = kvAddr[srcBlk] + srcOff*recBytes
 *   dstLogical = slot >> bsShift；dstOff = slot & (bs-1)；dstBlk = resTbl[dstLogical]
 *   dst = dstBase + ((dstBlk << bsShift) + dstOff) * recBytes
 *
 * WQE 镜像 8 字 × 64B（词平面布局 w0..w7，MTE3 按平面出货——转置成本未计入，
 * 见 host 报表声明）。
 */

#ifndef RESOLVE_VEC_COMMON_H
#define RESOLVE_VEC_COMMON_H

#include <cstdint>

// ── ABI 常量 ──
constexpr uint32_t RV_BLK = 256;          // 每块元素数（向量粒度，compile-time）
constexpr uint32_t RV_WQE_WORDS = 8;      // 每条 WQE 镜像 8 × u64（64B）
constexpr uint32_t RV_STATUS_WORDS = 16;  // 状态页 128B（16 × u64，MTE3 整页写回）

// ── 状态页布局（word 下标；周期均为 warmup 外的累计值）──
//  [0]  0xE1=已进入 / 0=完成 / 0x1000+ret=失败
//  [1]  hits（末轮）
//  [2]  cLoad   MTE2 装载（tok/slot 块）
//  [3]  cMask   V 过滤+压紧（Cast/Compare/GatherMask×2）
//  [4]  cOff    V 逻辑索引/偏移数学
//  [5]  cGath1  GatherDataCopy hostTbl+resTbl（int32 随机行）
//  [6]  cOff2   V kvOff（依赖 g1 结果）
//  [7]  cGath2  GatherDataCopy kvAddr（int64 随机）
//  [8]  cConstr V WQE 构造（w0/w4..w7）
//  [9]  cShip   MTE3 出货（8 词平面）
//  [10] cLoop   稳态总周期（权威口径）
//  [11] blocks  [12] repeats  [13] blk  [14] rowW  [15] 0x52565643FFEE 魔数
constexpr uint64_t RV_STAGE_ENTERED = 0xE1;
constexpr uint64_t RV_STATUS_FAIL_BASE = 0x1000;
constexpr uint64_t RV_STATUS_MAGIC = 0x52565643FFEEULL;

// ── 判读口径（host 报表内嵌）──
constexpr double RV_TARGET_EXCELLENT_NS = 13.0;   // 2× 引擎余量
constexpr double RV_TARGET_ENGINE_NS = 26.3;      // 38M/s 参照引擎速率

// ── kernel 参数（14 个拍平标量 + hostArgs 尾槽 = 15 槽）──
// resolve_vec(token, slot, hostTbl, resTbl, kvAddr, wqe, status,
//             nPairs, bsShift, recBytes, nRepeats, patternSeq, rowW, dstBase)

#endif  // RESOLVE_VEC_COMMON_H
