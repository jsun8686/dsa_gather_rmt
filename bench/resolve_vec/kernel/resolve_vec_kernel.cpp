/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * AIV-Direct 向量解析链微基准 kernel（fatbin 设备侧编译单元，符号原名 resolve_vec）。
 *
 * 形态乙（纯 AIV-Direct 三段流水）计算段判决实验：
 *   逐块链路 = MTE2 装载 → V 过滤/压紧(GatherMask) → V 偏移 → MTE2 GatherDataCopy ×3
 *   （hostTbl/resTbl 随机 int32 行 + kvAddr 随机 int64）→ V WQE 构造 → MTE3 出货。
 *   阻塞式单缓冲（保守上界）：每跨管切换 SetFlag/WaitFlag 硬同步，块间无重叠。
 *   GetSystemCycle 逐相计时（warmup 轮 rep=0 不计入），周期累计落状态页（MTE3 整页写回）。
 *
 * 工程纪律（aiv_urma_poc 实证，全部平移）：
 *   - 朴素 __global__ __aicore__（不带核型属性，fatbin 符号不改名）
 *   - 参数拍平标量（bisheng 结构体降级规避）
 *   - 状态写回走 UB 镜像 + DataCopy(MTE3) + SetFlag/WaitFlag<HardEvent::S_MTE3>
 *     （裸指针标量 GM 写对 host 恒不可见——PoC 真机结案）
 *   - c310 收尾 pipe_barrier/dsb/dci
 *
 * 保真声明（与 SIMT 内核 DsaSimtResolveHit 的差异，C 口径的已知偏差）：
 *   1) miss 闸门仅编码于 token<0（真实为 token<0||slot<0 双闸）——少 1 次
 *      CompareScalar+And，C 略乐观（~1 向量操作/条）；
 *   2) 三层越界校验（逻辑块不越表宽/物理块不越池）未向量化——C 略乐观；
 *   3) 地址数学在 int32 完成（bench 数据量级安全）再 Cast int64——真实内核需全程
 *      int64（操作数 ~2×）；
 *   4) WQE 词平面布局，MTE3 按平面出货——真实 SQ 需 64B/条连续（转置成本未计）；
 *   5) 常数字 w1/w2/w3/w7 一次性预填（模板词思想与 asccomm packed_sqe_template 同源）。
 *   ①②③④ 均为收敛方向一致的乐观偏差；主导未知项（随机收集速率）不受影响。
 *
 * API 可用性（本 bench 兼作验证）：GatherDataCopy/GatherParams/GatherPadParams 声明于
 * 盒上 CANN 的 kernel_operator 头（本地 asc-devkit 偏旧无此符号；arch35 mrope 与
 * arch92 sparse_flash_mla 生产实证）。首编译即完成可用性判决。
 */

#include "kernel_operator.h"
// GatherDataCopy/GatherParams/ScatterDataCopy：本 CANN（9.3.0-beta.2）的 kernel_operator.h
// 包含链不自动引入 gather/scatter DMA 接口头（更新版 CANN 自动含——ops-transformer 的 mrope
// 因此免显式包含）。显式引入，头守卫幂等，新旧版本通吃。
#include "basic_api/kernel_operator_vec_gather_intf.h"

#include "resolve_vec_common.h"

using namespace AscendC;

namespace {

constexpr TEventID EVT_MTE2_V = 0;  // MTE2 → V 就绪
constexpr TEventID EVT_V_MTE2 = 1;  // V → MTE2（偏移就绪）
constexpr TEventID EVT_V_MTE3 = 2;  // V → MTE3（WQE 就绪）
constexpr TEventID EVT_MTE3_S = 3;  // MTE3 完成 → 标量
constexpr TEventID EVT_S_MTE3 = 4;  // 标量写 UB → MTE3 可见

// 状态页整页刷出（PoC PocStatusFlush 同款舞步）
inline __aicore__ void RvFlushStatus(TPipe &pipe, LocalTensor<uint64_t> &st, GlobalTensor<uint64_t> &stGm)
{
    (void)pipe;
    SetFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
    WaitFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
    DataCopy(stGm, st, RV_STATUS_WORDS);
    SetFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
    WaitFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
}

// c310 平台 kernel 收尾约定（fatbin 纯设备编译不经过 stub 生成器，手动补齐）
inline __aicore__ void RvKernelEpilogue()
{
#if defined(__DAV_C310__)
    pipe_barrier(PIPE_ALL);
    dsb(mem_dsb_t::DSB_ALL);
    dci();
#endif
}

}  // namespace

extern "C" __global__ __aicore__ void resolve_vec(uint64_t tokenAddr, uint64_t slotAddr,
                                                   uint64_t hostTblAddr, uint64_t resTblAddr,
                                                   uint64_t kvAddrAddr, uint64_t wqeAddr,
                                                   uint64_t statusAddr, uint64_t nPairs,
                                                   uint64_t bsShift, uint64_t recBytes,
                                                   uint64_t nRepeats, uint64_t patternSeq,
                                                   uint64_t rowW, uint64_t dstBase)
{
    if (GetBlockIdx() == 0) {
        (void)patternSeq;  // 模式已烘焙进数据（host 构造侧），此处仅 ABI 透传
        int32_t ret = 0;
        if (nPairs == 0 || (nPairs % RV_BLK) != 0 || rowW == 0 || bsShift > 20 ||
            recBytes > 0x7FFFFFFF || nRepeats == 0) {
            ret = 1;  // 参数非法（host 侧已保证，防御兜底）
        }

        // ── 管线与缓冲 ──
        TPipe pipe;
        TBuf<TPosition::VECOUT> stBuf;
        pipe.InitBuffer(stBuf, RV_STATUS_WORDS * 8);
        LocalTensor<uint64_t> st = stBuf.Get<uint64_t>();

        TBuf<TPosition::VECCALC> bTok, bSlot, bTokH, bSel, bCTok, bCSlot;
        TBuf<TPosition::VECCALC> bSrcLog, bDstLog, bSrcLogS, bDstLogS, bSrcOff32, bDstOff32, bSrcOffT, bDstOffSh;
        TBuf<TPosition::VECCALC> bSrcOff64, bDstOff64, bKvOff64, bSrcBlk, bDstBlk, bSrcBlkS;
        TBuf<TPosition::VECCALC> bKv64, bKv32, bSrcScaled, bSrc32, bDstBlkT, bDstOffT, bDstScaled, bDst32;
        TBuf<TPosition::VECCALC> bIdx, bWqe;
        pipe.InitBuffer(bTok, RV_BLK * 4);
        pipe.InitBuffer(bSlot, RV_BLK * 4);
        pipe.InitBuffer(bTokH, RV_BLK * 2);
        pipe.InitBuffer(bSel, RV_BLK);
        pipe.InitBuffer(bCTok, RV_BLK * 4);
        pipe.InitBuffer(bCSlot, RV_BLK * 4);
        pipe.InitBuffer(bSrcLog, RV_BLK * 4);
        pipe.InitBuffer(bDstLog, RV_BLK * 4);
        pipe.InitBuffer(bSrcLogS, RV_BLK * 4);
        pipe.InitBuffer(bDstLogS, RV_BLK * 4);
        pipe.InitBuffer(bSrcOff32, RV_BLK * 4);
        pipe.InitBuffer(bDstOff32, RV_BLK * 4);
        pipe.InitBuffer(bSrcOffT, RV_BLK * 4);
        pipe.InitBuffer(bDstOffSh, RV_BLK * 4);
        pipe.InitBuffer(bSrcOff64, RV_BLK * 8);
        pipe.InitBuffer(bDstOff64, RV_BLK * 8);
        pipe.InitBuffer(bKvOff64, RV_BLK * 8);
        pipe.InitBuffer(bSrcBlk, RV_BLK * 4);
        pipe.InitBuffer(bDstBlk, RV_BLK * 4);
        pipe.InitBuffer(bSrcBlkS, RV_BLK * 4);
        pipe.InitBuffer(bKv64, RV_BLK * 8);
        pipe.InitBuffer(bKv32, RV_BLK * 4);
        pipe.InitBuffer(bSrcScaled, RV_BLK * 4);
        pipe.InitBuffer(bSrc32, RV_BLK * 4);
        pipe.InitBuffer(bDstBlkT, RV_BLK * 4);
        pipe.InitBuffer(bDstOffT, RV_BLK * 4);
        pipe.InitBuffer(bDstScaled, RV_BLK * 4);
        pipe.InitBuffer(bDst32, RV_BLK * 4);
        pipe.InitBuffer(bIdx, RV_BLK * 4);
        pipe.InitBuffer(bWqe, RV_BLK * RV_WQE_WORDS * 8);
        LocalTensor<int32_t> tok = bTok.Get<int32_t>();
        LocalTensor<int32_t> slot = bSlot.Get<int32_t>();
        LocalTensor<half> tokH = bTokH.Get<half>();
        LocalTensor<uint8_t> sel = bSel.Get<uint8_t>();
        LocalTensor<int32_t> cTok = bCTok.Get<int32_t>();
        LocalTensor<int32_t> cSlot = bCSlot.Get<int32_t>();
        LocalTensor<int32_t> srcLog = bSrcLog.Get<int32_t>();
        LocalTensor<int32_t> dstLog = bDstLog.Get<int32_t>();
        LocalTensor<int32_t> srcLogS = bSrcLogS.Get<int32_t>();
        LocalTensor<int32_t> dstLogS = bDstLogS.Get<int32_t>();
        LocalTensor<int32_t> srcOff32 = bSrcOff32.Get<int32_t>();
        LocalTensor<int32_t> dstOff32 = bDstOff32.Get<int32_t>();
        LocalTensor<int32_t> srcOffT = bSrcOffT.Get<int32_t>();
        LocalTensor<int32_t> dstOffSh = bDstOffSh.Get<int32_t>();
        LocalTensor<int64_t> srcOff64 = bSrcOff64.Get<int64_t>();
        LocalTensor<int64_t> dstOff64 = bDstOff64.Get<int64_t>();
        LocalTensor<int64_t> kvOff64 = bKvOff64.Get<int64_t>();
        LocalTensor<int32_t> srcBlk = bSrcBlk.Get<int32_t>();
        LocalTensor<int32_t> dstBlk = bDstBlk.Get<int32_t>();
        LocalTensor<int32_t> srcBlkS = bSrcBlkS.Get<int32_t>();
        LocalTensor<int64_t> kv64 = bKv64.Get<int64_t>();
        LocalTensor<int32_t> kv32 = bKv32.Get<int32_t>();
        LocalTensor<int32_t> srcScaled = bSrcScaled.Get<int32_t>();
        LocalTensor<int32_t> src32 = bSrc32.Get<int32_t>();
        LocalTensor<int32_t> dstBlkT = bDstBlkT.Get<int32_t>();
        LocalTensor<int32_t> dstOffT = bDstOffT.Get<int32_t>();
        LocalTensor<int32_t> dstScaled = bDstScaled.Get<int32_t>();
        LocalTensor<int32_t> dst32 = bDst32.Get<int32_t>();
        LocalTensor<int32_t> idx = bIdx.Get<int32_t>();
        LocalTensor<int64_t> wqe = bWqe.Get<int64_t>();

        // ── GM 视图 ──
        GlobalTensor<uint64_t> stGm;
        GlobalTensor<int32_t> tokGm, slotGm, hostTblGm, resTblGm;
        GlobalTensor<int64_t> kvGm, wqeGm;
        stGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(statusAddr), RV_STATUS_WORDS);
        tokGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(tokenAddr), nPairs);
        slotGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(slotAddr), nPairs);
        hostTblGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(hostTblAddr), rowW);
        resTblGm.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t *>(resTblAddr), rowW);
        kvGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(kvAddrAddr), rowW);
        const uint64_t nBlocks = nPairs / RV_BLK;
        wqeGm.SetGlobalBuffer(reinterpret_cast<__gm__ int64_t *>(wqeAddr), nBlocks * RV_WQE_WORDS * RV_BLK);

        // ── 状态页初值 + ENTERED 标记（写回走 PoC 纪律）──
        for (uint32_t i = 0; i < RV_STATUS_WORDS; ++i) {
            st(i) = 0;
        }
        st(15) = RV_STATUS_MAGIC;
        st(0) = RV_STAGE_ENTERED;
        RvFlushStatus(pipe, st, stGm);

        // ── 预填（稳态计时外，全部 V 管线自产——规避标量→V/MTE3 可见性问题）：
        //    idx = 0..255（CreateVecIndex，S 入 V 出原语）；常数词平面 w1/w2/w3/w7（Duplicate）。
        //    若 Duplicate<int64> 在当前 CANN 不可用，退化为标量 SetValue + S_MTE3 同步
        //    （PoC PocStatusSet 同款舞步）。
        CreateVecIndex(idx, static_cast<int32_t>(0), RV_BLK);
        PipeBarrier<PIPE_V>();
        Duplicate(wqe[1 * RV_BLK], static_cast<int64_t>(0x1111111111111111ULL), RV_BLK);
        Duplicate(wqe[2 * RV_BLK], static_cast<int64_t>(0x2222222222222222ULL), RV_BLK);
        Duplicate(wqe[3 * RV_BLK], static_cast<int64_t>(0x3333333333333333ULL), RV_BLK);
        Duplicate(wqe[7 * RV_BLK], static_cast<int64_t>(recBytes), RV_BLK);

        // ── 稳态循环（rep=0 为 warmup，不计入周期）──
        int64_t cLoad = 0, cMask = 0, cOff = 0, cG1 = 0, cOff2 = 0, cG2 = 0, cCon = 0, cShip = 0, cLoop = 0;
        uint64_t hitsLast = 0;
        const int32_t shift = static_cast<int32_t>(bsShift);
        const int32_t recB = static_cast<int32_t>(recBytes);
        const int32_t base32 = static_cast<int32_t>(dstBase);

        if (ret == 0) {
            for (uint64_t rep = 0; rep <= nRepeats; ++rep) {
                const bool timed = (rep != 0);
                const int64_t tRep = timed ? GetSystemCycle() : 0;
                for (uint64_t b = 0; b < nBlocks; ++b) {
                    // ── Phase load：MTE2 装载 tok/slot 块 ──
                    const int64_t t0 = GetSystemCycle();
                    DataCopy(tok, tokGm[b * RV_BLK], RV_BLK);
                    DataCopy(slot, slotGm[b * RV_BLK], RV_BLK);
                    SetFlag<HardEvent::MTE2_V>(EVT_MTE2_V);
                    WaitFlag<HardEvent::MTE2_V>(EVT_MTE2_V);
                    const int64_t t1 = GetSystemCycle();

                    // ── Phase mask：V 过滤 + GatherMask 压紧 ──
                    // miss 闸门：token >= 0（保真声明①：单闸）
                    Cast(tokH, tok, RoundMode::CAST_ROUND, RV_BLK);
                    PipeBarrier<PIPE_V>();
                    CompareScalar(sel, tokH, static_cast<half>(0.0f), CMPMODE::GE, RV_BLK);
                    PipeBarrier<PIPE_V>();
                    LocalTensor<uint32_t> selW = sel.ReinterpretCast<uint32_t>();
                    GatherMaskParams gmp;
                    gmp.src0BlockStride = 1;
                    gmp.repeatTimes = 1;
                    gmp.src0RepeatStride = 8;
                    gmp.src1RepeatStride = 1;
                    uint64_t rsvdTok = 0;
                    uint64_t rsvdSlot = 0;
                    GatherMask(cTok, tok, selW, true, RV_BLK, gmp, rsvdTok);
                    GatherMask(cSlot, slot, selW, true, RV_BLK, gmp, rsvdSlot);
                    PipeBarrier<PIPE_V>();  // 压紧结果供后续 V 消费（保守屏障）
                    const int32_t nHit = static_cast<int32_t>(rsvdTok);
                    if (rsvdTok != rsvdSlot || nHit < 0 || static_cast<uint32_t>(nHit) > RV_BLK) {
                        ret = 2;  // 压紧计数异常（sel 双 GatherMask 必须一致）
                    }
                    const int64_t t2 = GetSystemCycle();

                    if (ret != 0) {
                        break;
                    }
                    if (nHit > 0) {
                        const int32_t nA32 = (nHit + 7) & ~7;   // 4B/2B 型向量操作对齐粒度
                        const int32_t nA64 = (nHit + 3) & ~3;   // 8B 型对齐粒度

                        // ── Phase off：V 逻辑索引与收集偏移 ──
                        ShiftRight(srcLog, cTok, shift, nA32);
                        ShiftRight(dstLog, cSlot, shift, nA32);
                        // Ands 不支持 int32（310 ISA 位运算标量型限 i16/u16/i64/u64）——
                        // 算术恒等替换：off = token − (logical << bsShift)
                        ShiftLeft(srcOffT, srcLog, shift, nA32);
                        ShiftLeft(dstOffSh, dstLog, shift, nA32);
                        Sub(srcOff32, cTok, srcOffT, nA32);
                        Sub(dstOff32, cSlot, dstOffSh, nA32);
                        Muls(srcLogS, srcLog, 4, nA32);  // hostTbl 行内字节偏移
                        Muls(dstLogS, dstLog, 4, nA32);  // resTbl 行内字节偏移
                        Cast(srcOff64, srcLogS, RoundMode::CAST_NONE, nA64);
                        Cast(dstOff64, dstLogS, RoundMode::CAST_NONE, nA64);
                        SetFlag<HardEvent::V_MTE2>(EVT_V_MTE2);
                        WaitFlag<HardEvent::V_MTE2>(EVT_V_MTE2);
                        const int64_t t3 = GetSystemCycle();

                        // ── Phase g1：随机 int32 行收集（hostTbl + resTbl）──
                        // 构造签名 (uint16 offsetCount, uint32 len, uint32 stride)——花括号
                        // 初始化须显式转型防窄化（mrope 同款写法）
                        GatherParams gp4{static_cast<uint16_t>(nHit), static_cast<uint32_t>(4),
                                         static_cast<uint32_t>(4)};
                        GatherPadParams<int32_t> pad32;
                        GatherDataCopy(srcBlk, hostTblGm, srcOff64, gp4, pad32);
                        GatherDataCopy(dstBlk, resTblGm, dstOff64, gp4, pad32);
                        SetFlag<HardEvent::MTE2_V>(EVT_MTE2_V);
                        WaitFlag<HardEvent::MTE2_V>(EVT_MTE2_V);
                        const int64_t t4 = GetSystemCycle();

                        // ── Phase off2：V kvOff（依赖 g1 的 srcBlk）──
                        Muls(srcBlkS, srcBlk, 8, nA32);  // kvAddr 表字节偏移
                        Cast(kvOff64, srcBlkS, RoundMode::CAST_NONE, nA64);
                        SetFlag<HardEvent::V_MTE2>(EVT_V_MTE2);
                        WaitFlag<HardEvent::V_MTE2>(EVT_V_MTE2);
                        const int64_t t5 = GetSystemCycle();

                        // ── Phase g2：随机 int64 收集（kvAddr）──
                        GatherParams gp8{static_cast<uint16_t>(nHit), static_cast<uint32_t>(8),
                                         static_cast<uint32_t>(8)};
                        GatherPadParams<int64_t> pad64;
                        GatherDataCopy(kv64, kvGm, kvOff64, gp8, pad64);
                        SetFlag<HardEvent::MTE2_V>(EVT_MTE2_V);
                        WaitFlag<HardEvent::MTE2_V>(EVT_MTE2_V);
                        const int64_t t6 = GetSystemCycle();

                        // ── Phase constr：V WQE 词平面构造 ──
                        Cast(kv32, kv64, RoundMode::CAST_NONE, nA32);
                        PipeBarrier<PIPE_V>();  // 宽度变更 Cast 后按生产先例加屏障
                        Muls(srcScaled, srcOff32, recB, nA32);
                        Add(src32, kv32, srcScaled, nA32);
                        ShiftLeft(dstBlkT, dstBlk, shift, nA32);
                        Add(dstOffT, dstBlkT, dstOff32, nA32);
                        Muls(dstScaled, dstOffT, recB, nA32);
                        Adds(dst32, dstScaled, base32, nA32);
                        LocalTensor<int64_t> w0 = wqe[0 * RV_BLK];
                        LocalTensor<int64_t> w4 = wqe[4 * RV_BLK];
                        LocalTensor<int64_t> w5 = wqe[5 * RV_BLK];
                        LocalTensor<int64_t> w6 = wqe[6 * RV_BLK];
                        Cast(w0, idx, RoundMode::CAST_NONE, nA64);
                        Cast(w4, cTok, RoundMode::CAST_NONE, nA64);
                        Cast(w5, dst32, RoundMode::CAST_NONE, nA64);
                        Cast(w6, src32, RoundMode::CAST_NONE, nA64);
                        SetFlag<HardEvent::V_MTE3>(EVT_V_MTE3);
                        WaitFlag<HardEvent::V_MTE3>(EVT_V_MTE3);
                        const int64_t t7 = GetSystemCycle();

                        // ── Phase ship：MTE3 词平面出货（8 × 2KB）──
                        for (uint32_t w = 0; w < RV_WQE_WORDS; ++w) {
                            DataCopy(wqeGm[(b * RV_WQE_WORDS + w) * RV_BLK], wqe[w * RV_BLK], RV_BLK);
                        }
                        SetFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                        WaitFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                        const int64_t t8 = GetSystemCycle();

                        if (timed) {
                            cLoad += t1 - t0;
                            cMask += t2 - t1;
                            cOff += t3 - t2;
                            cG1 += t4 - t3;
                            cOff2 += t5 - t4;
                            cG2 += t6 - t5;
                            cCon += t7 - t6;
                            cShip += t8 - t7;
                        }
                    } else if (timed) {
                        cLoad += t1 - t0;
                        cMask += t2 - t1;
                    }
                    if (timed && b + 1 == nBlocks) {
                        hitsLast = static_cast<uint64_t>(nHit);  // 末块命中数（参考值）
                    }
                }
                if (timed) {
                    cLoop += GetSystemCycle() - tRep;
                }
                if (ret != 0) {
                    break;
                }
            }
        }

        // ── 状态页终值 + 整页写回 ──
        st(0) = (ret == 0) ? 0 : (RV_STATUS_FAIL_BASE + static_cast<uint64_t>(ret));
        st(1) = hitsLast;
        st(2) = static_cast<uint64_t>(cLoad);
        st(3) = static_cast<uint64_t>(cMask);
        st(4) = static_cast<uint64_t>(cOff);
        st(5) = static_cast<uint64_t>(cG1);
        st(6) = static_cast<uint64_t>(cOff2);
        st(7) = static_cast<uint64_t>(cG2);
        st(8) = static_cast<uint64_t>(cCon);
        st(9) = static_cast<uint64_t>(cShip);
        st(10) = static_cast<uint64_t>(cLoop);
        st(11) = nBlocks;
        st(12) = nRepeats;
        st(13) = RV_BLK;
        st(14) = rowW;
        st(15) = RV_STATUS_MAGIC;
        RvFlushStatus(pipe, st, stGm);
    }
    RvKernelEpilogue();
}
