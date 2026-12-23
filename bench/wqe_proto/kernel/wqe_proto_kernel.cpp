/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto P1 内核（fatbin 设备侧编译单元，符号原名 wqe_proto）。
 *
 * 形态乙 P1 最小协议闭环：不经组批 API，直构 read WQE 线协议字 → MTE3 整批出货到
 * SQ 环 → 门铃 = 边界 WQE 经 DWQE 窗口双段 MTE3 拷贝（载荷段先落、头域段最后落，
 * 镜像 asccomm_simt_ring_dwqe 的"头域字最后"发布序）→ CQ 自管轮询回收（镜像
 * poll_cq 的 owner 位判定 / entry_idx 跳距推进 / CQ doorbell 信用返还）。
 *
 * 批结构（镜像组批 API 的 publisher 语义，asccomm_simt_batch_total_bb 同账）：
 *   nReg 条常规 WQE（1BB、sge_num=1、cqe=1）经 MTE3 写入 SQ 环 [head, head+nReg)；
 *   末条边界 WQE（2-SGE 拆分形态、占 2BB 环账面、只写 DWQE 窗口不写环）承载本批
 *   第 chunk 条记录——头域（w0/w1）落地即触发引擎消费整批（含窗口前全部环内 WQE，
 *   此即组批 commit 的门铃语义）。head 推进 = nReg+2 BB；wqe_cnt 推进 = chunk。
 *
 * P1 专测风险（结果落状态页）：
 *   R2 MTE3→SQ/窗口的引擎可见性与消费顺序（双段拷贝）；
 *   R3 CQ doorbell（4B 寄存器）以 scalar volatile 写返还是否可见——若引擎在
 *      ~cqDepth 个 CQE 后停摆，超时码 501 + 状态页 [2] cqDepth 即判决签名。
 *
 * 工程纪律（aiv_urma_poc 实证平移）：朴素 __global__ __aicore__、参数拍平标量、
 * 状态页 UB 镜像 + DataCopy(MTE3) 整页写回 + SetFlag/WaitFlag<HardEvent::S_MTE3>、
 * c310 收尾 pipe_barrier/dsb/dci。S2 标量构造（KISS；P2 升级 Reg 向量段）。
 */

#include "kernel_operator.h"
#include "asccomm/asccomm.h"                       // E3 库对照：asc::asccomm_impl AIV 经典 API（产品内核同源）
#include "c_api/vector_datamove/vector_datamove.h"  // E1：asc_copy_ub2gm_align / asc_store_l2_cache_mode

#include "wqe_proto_common.h"

using namespace AscendC;

namespace {

constexpr TEventID EVT_S_MTE3 = 0;  // 标量写 UB → MTE3 可见
constexpr TEventID EVT_MTE3_S = 1;  // MTE3 完成 → 标量

// head_addr（u64 GM）：低 32 = cur_head（BB 计数），高 32 = wqe_cnt（已提交 CQE 计数）
// —— asccomm_simt_utils.h:49-66 同源
inline __aicore__ uint32_t WpHeadIdx(uint64_t v)
{
    return static_cast<uint32_t>(v & 0xFFFFFFFFU);
}

inline __aicore__ uint32_t WpWqeCnt(uint64_t v)
{
    return static_cast<uint32_t>(v >> 32U);
}

inline __aicore__ uint64_t WpAdvanceHead(uint64_t v, uint32_t bbCnt, uint32_t cqeCnt)
{
    const uint32_t nextHead = WpHeadIdx(v) + bbCnt;
    const uint32_t nextCnt = WpWqeCnt(v) + cqeCnt;
    return static_cast<uint64_t>(nextHead) | (static_cast<uint64_t>(nextCnt) << 32U);
}

// 读前失效覆盖 addr 的缓存行（SIMT has_batch_sq_space:411 的 asc_dcci_single 语义镜像；
// 经典内核用 DataCacheCleanAndInvalid 单行形式——计数器区（0x12 族）可能被引擎侧推进，
// 跨批读前必须失效——批 2 停摆的头号嫌疑）
inline __aicore__ void WpDcciRefresh(uint64_t addr)
{
    GlobalTensor<uint8_t> t;
    t.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t *>(addr & ~63ULL), 1);
    DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(t[0]);
}

// SQ 空间预留（asccomm_simt_try_reserve 镜像 + 读前 dcci + 原始读回诊断导出）
inline __aicore__ bool WpTryReserve(uint64_t headAddrVal, uint32_t tailAddrVal, uint32_t sqDepth,
                                    uint32_t bbCnt, uint32_t cqeCnt, uint64_t &headVal, uint64_t &dbgHeadRd,
                                    uint32_t &dbgTailRd)
{
    WpDcciRefresh(headAddrVal);
    WpDcciRefresh(tailAddrVal);
    volatile uint64_t *headAddr = reinterpret_cast<volatile uint64_t *>(headAddrVal);
    volatile uint32_t *tailAddr = reinterpret_cast<volatile uint32_t *>(tailAddrVal);
    headVal = *headAddr;
    dbgHeadRd = headVal;
    const uint32_t curHead = WpHeadIdx(headVal);
    const uint32_t used = curHead - *tailAddr;
    dbgTailRd = *tailAddr;
    if (used > sqDepth || bbCnt > sqDepth - used) {
        return false;
    }
    *headAddr = WpAdvanceHead(headVal, bbCnt, cqeCnt);
    return true;
}

// 消费一条 CQE（asccomm_aiv_urma.h:870-939 poll_cq_impl 镜像）：
//   **CQE 读用 ld_dev（设备读，绕 L2）**——轮询先于引擎写入时，普通 volatile 读会把零行
//   拉进 L2，引擎写内存不失效核侧 L2 → 百万次重读命中陈旧零行 → 501 + forensic=0
//   （mode 2 静默根因；库 :904 同款 ld_dev）。owner 位（word0 bit2）与消费轮次奇偶
//   相反 = 新 CQE；status/substatus 非零 = 引擎错误；entry_idx（word1 低 16 位）为
//   完成方 SQ 槽，跳距推进 sq_tail（:939 同款）。
// 返回 0 成功 / 501 超时 / 601 CQE 状态错（现场写入 forensic）。
inline __aicore__ int32_t WpPollOne(uint64_t cqVa, uint32_t cqeSize, uint32_t cqDepth, uint32_t cqMask,
                                    uint32_t sqDepth, uint32_t sqMask, uint32_t &cqConsume, uint32_t &sqTail,
                                    uint64_t &forensic)
{
    __gm__ uint32_t *cw = reinterpret_cast<__gm__ uint32_t *>(cqVa + cqeSize * (cqConsume & cqMask));
    const uint32_t staleParity = (cqConsume / cqDepth) & 1U;
    uint32_t retry = 0;
    // DW0/DW1 一次 8B 设备读（:903-905 同款）——绕 L2 取引擎写入真值
    uint64_t cqeWords = ld_dev(reinterpret_cast<__gm__ uint64_t *>(cw), 0);
    uint32_t cqeFlags = static_cast<uint32_t>(cqeWords);
    while (((cqeFlags >> 2U) & 1U) == staleParity && retry < WP_MAX_CQ_RETRY) {
        cqeWords = ld_dev(reinterpret_cast<__gm__ uint64_t *>(cw), 0);
        cqeFlags = static_cast<uint32_t>(cqeWords);
        ++retry;
    }
    if (retry >= WP_MAX_CQ_RETRY) {
        forensic = cqeFlags;
        return 501;
    }
    const uint32_t status = (cqeFlags >> 24U) & 0xFFU;
    const uint32_t subStatus = (cqeFlags >> 16U) & 0xFFU;
    if (status != 0U || subStatus != 0U) {
        forensic = cqeFlags;
        return 601;
    }
    const uint32_t entryIdx = static_cast<uint32_t>(cqeWords >> 32U) & 0xFFFFU;
    sqTail += ((entryIdx - sqTail) & sqMask) + 1U;
    ++cqConsume;
    return 0;
}

inline __aicore__ void WpFlushStatus(LocalTensor<uint64_t> &st, GlobalTensor<uint64_t> &stGm)
{
    SetFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
    WaitFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
    DataCopy(stGm, st, 64);  // 状态页 + 取证页 + 回读页整 512B
    SetFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
    WaitFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
}

inline __aicore__ void WpKernelEpilogue()
{
#if defined(__DAV_C310__)
    pipe_barrier(PIPE_ALL);
    dsb(mem_dsb_t::DSB_ALL);
    dci();
#endif
}

}  // namespace

extern "C" __global__ __aicore__ void wqe_proto(uint64_t channel, uint64_t localBase, uint64_t remoteBase,
                                                uint64_t recBytes, uint64_t nRecords, uint64_t statusAddr,
                                                uint64_t batchSize, uint64_t bellMode)
{
    if (GetBlockIdx() == 0) {
        int32_t ret = 0;
        if (channel == 0 || recBytes == 0 || recBytes > 0xFFFFFFFFULL || nRecords == 0 || statusAddr == 0 ||
            batchSize == 0 || batchSize > 512 || bellMode > 3) {
            ret = 101;  // 参数非法（batch 上限 = UB 批缓冲容量；mode 3 = E3 库对照）
        }

        // ── 管线与缓冲 ──
        TPipe pipe;
        TBuf<TPosition::VECOUT> stBuf;
        pipe.InitBuffer(stBuf, 512);  // 状态页 128B + 取证页 128B + 回读页 128B（word 32..39）
        LocalTensor<uint64_t> st = stBuf.Get<uint64_t>();
        TBuf<TPosition::VECCALC> batchBuf;
        pipe.InitBuffer(batchBuf, 33024);  // 512 批上限 + mode 2 边界 WQE 16 词余量（32832B 实需）
        LocalTensor<uint64_t> wqe = batchBuf.Get<uint64_t>();
        TBuf<TPosition::VECCALC> winBuf;
        pipe.InitBuffer(winBuf, WP_DWQE_SIZE);
        LocalTensor<uint64_t> win = winBuf.Get<uint64_t>();

        GlobalTensor<uint64_t> stGm;
        stGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(statusAddr), 64);
        for (uint32_t i = 0; i < 64; ++i) {
            st(i) = 0;
        }
        st(13) = WP_STATUS_MAGIC;
        st(0) = WP_STAGE_ENTERED;
        WpFlushStatus(st, stGm);

        // ── 通道几何解析（实体层=Wp 镜像 u64 字段——库 ChannelEntity 的指针型字段在
        //    设备编译触发"pointer address space cast"后端错误；上下文层=库类型，
        //    修 tokenId 偏移 bug（镜像 bufferInfo 多套一层 type → rma 联合体 +8 → 读 0；
        //    库实测 0x010bb）——E3 同款库路径 inner_def.h:194-318 ──
        __gm__ WpChannelEntity *ent = reinterpret_cast<__gm__ WpChannelEntity *>(channel);
        __gm__ asc::SqContext *sqCtx = reinterpret_cast<__gm__ asc::SqContext *>(ent->sqContextAddr);
        __gm__ asc::CqContext *cqCtx = reinterpret_cast<__gm__ asc::CqContext *>(ent->cqContextAddr);
        __gm__ asc::RegedBufferEntity *rbuf = reinterpret_cast<__gm__ asc::RegedBufferEntity *>(ent->remoteBufferAddr);
        const uint64_t sqVa = sqCtx->contextInfo.ubJfs.sqVa;
        const uint64_t headAddrVal = sqCtx->contextInfo.ubJfs.headAddr;   // 0x12 计数器族
        const uint32_t tailAddrVal = static_cast<uint32_t>(sqCtx->contextInfo.ubJfs.tailAddr);
        volatile uint64_t *headAddr = reinterpret_cast<volatile uint64_t *>(headAddrVal);
        volatile uint32_t *tailAddr = reinterpret_cast<volatile uint32_t *>(tailAddrVal);
        const uint64_t dbVa = sqCtx->contextInfo.ubJfs.dbVa;
        const uint32_t wqeSize = sqCtx->contextInfo.ubJfs.wqeSize;
        const uint32_t sqDepth = sqCtx->contextInfo.ubJfs.sqDepth;
        const uint32_t tpId = sqCtx->contextInfo.ubJfs.tpID;
        // remoteEID 逐字节装配（__gm__ 指针不可 reinterpret_cast 为普通指针——地址空间类型
        // 系统约束；16 次标量字节读为初始化期一次性开销）
        uint64_t eidL = 0;
        uint64_t eidH = 0;
        for (uint32_t b = 0; b < 8U; ++b) {
            eidL |= static_cast<uint64_t>(sqCtx->contextInfo.ubJfs.remoteEID[b]) << (8U * b);
            eidH |= static_cast<uint64_t>(sqCtx->contextInfo.ubJfs.remoteEID[8U + b]) << (8U * b);
        }
        const uint64_t cqVa = cqCtx->contextInfo.ubJfc.scqVa;
        const uint64_t cqDbVa = cqCtx->contextInfo.ubJfc.dbVa;  // CQ 门铃寄存器（MMIO 族——st_dev 直写）
        volatile uint32_t *cqTailAddr = reinterpret_cast<volatile uint32_t *>(cqCtx->contextInfo.ubJfc.tailAddr);
        const uint32_t cqeSize = cqCtx->contextInfo.ubJfc.cqeSize;
        const uint32_t cqDepth = cqCtx->contextInfo.ubJfc.cqDepth;
        const uint32_t remoteTokenId = rbuf->bufferInfo.rma.protectionInfo.memInfo.ub.tokenId;
        const uint32_t remoteTokenValue = rbuf->bufferInfo.rma.protectionInfo.memInfo.ub.tokenValue;
        const uint64_t window = dbVa - WP_DWQE_DB_OFFSET;

        st(1) = sqDepth;
        st(2) = cqDepth;
        st(3) = wqeSize | (static_cast<uint64_t>(cqeSize) << 16U);
        if (ret == 0 && (sqDepth == 0 || (sqDepth & (sqDepth - 1U)) != 0U)) {
            ret = 102;  // owner 位奇偶假设要求 sqDepth 为 2 的幂
        }
        if (ret == 0 && (wqeSize != WP_WQE_BB_SIZE || cqDepth == 0 || (cqDepth & (cqDepth - 1U)) != 0U ||
                         cqeSize < 16)) {
            ret = 102;
        }

        // ── 模板词（word1 两形态：常规 sge_num=1 / 边界 sge_num=2）──
        const uint64_t word1Reg = static_cast<uint64_t>(tpId & 0xFFFFFFU) | (1ULL << 24U) |
                                  (static_cast<uint64_t>(remoteTokenId & 0xFFFFFU) << 32U);
        const uint64_t word1Bnd = static_cast<uint64_t>(tpId & 0xFFFFFFU) | (2ULL << 24U) |
                                  (static_cast<uint64_t>(remoteTokenId & 0xFFFFFU) << 32U);

        int64_t cConstr = 0, cShip = 0, cBell = 0, cPoll = 0, cLoop = 0;
        uint64_t postedCqe = 0;
        uint64_t doneBatches = 0;
        // 计数器初读（dcci 刷新后读——0x12 族读纪律）
        WpDcciRefresh(headAddrVal);
        WpDcciRefresh(tailAddrVal);
        uint32_t sqTail = *tailAddr;
        WpDcciRefresh(cqCtx->contextInfo.ubJfc.tailAddr);
        uint32_t cqConsume = *cqTailAddr;
        // 取证现场（末次批）：host 据此判读 + 内核侧回读（MTE3 落地判别）
        uint64_t lastHeadVal = 0;
        uint32_t lastCqConsume = 0;
        uint32_t lastHead0 = 0;
        uint64_t lastWinW0 = 0;
        uint32_t lastNReg = 0;
        uint64_t rbRingW0 = 0;
        uint64_t rbRingW1 = 0;
        uint64_t rbWinW0 = 0;
        uint64_t rbWinW1 = 0;
        uint64_t expRingW0 = 0;
        uint64_t dbgHeadRd = 0;   // 末次 reserve 的 head 计数器原始读回（跨批记账诊断）
        uint32_t dbgTailRd = 0;   // 末次 reserve 的 tail 计数器原始读回
        const uint32_t sqMask = sqDepth - 1U;
        const uint32_t cqMask = cqDepth - 1U;
        uint64_t forensic = 0;

        if (ret == 0 && bellMode == 3U) {
            // ── E3 库对照：asc::asccomm_impl AIV 经典 API 走完整提交/回收链路——
            //    init(512B VECOUT) → 分块 read_nbi<false> 攒 WQE → commit（库内
            //    st_dev 门铃+实体账本+cache_write_through）→ drain（库内 CQ 轮询）。
            //    判决：drain 成功 = 宿主侧建链无恙，我们手搓三件套有差（用回读的库
            //    WQE 逐词 diff）；drain 超时 = 宿主侧建链问题（内核侧无嫌疑）。
            const int64_t t0 = GetSystemCycle();
            TBuf<TPosition::VECOUT> wsBuf;
            pipe.InitBuffer(wsBuf, WP_HCOMM_WS_SIZE);
            LocalTensor<uint8_t> ws = wsBuf.Get<uint8_t>();
            asc::asccomm_impl<asc::COMM_PROTOCOL_UB_CTP> comm;
            int32_t hret = comm.init(ws, WP_HCOMM_WS_SIZE);
            if (hret != 0) {
                ret = 401;
                forensic = static_cast<uint64_t>(static_cast<uint32_t>(hret));
            }
            uint64_t off = 0;
            const uint64_t total = nRecords * recBytes;
            const uint64_t chunkBytes = batchSize * recBytes;
            while (off < total && ret == 0) {
                const uint64_t cur = (total - off < chunkBytes) ? (total - off) : chunkBytes;
                hret = comm.template read_nbi<false>(channel, reinterpret_cast<GM_ADDR>(localBase + off),
                                                     reinterpret_cast<GM_ADDR>(remoteBase + off), cur);
                if (hret != 0) {
                    ret = 402;
                    forensic = (off & 0xFFFFULL) | (static_cast<uint64_t>(static_cast<uint32_t>(hret)) << 16U);
                    break;
                }
                off += cur;
                doneBatches += (cur == chunkBytes) ? 1U : 0U;
            }
            if (ret == 0) {
                hret = comm.commit(channel);
                if (hret != 0) {
                    ret = 403;
                    forensic = static_cast<uint64_t>(static_cast<uint32_t>(hret));
                }
            }
            if (ret == 0) {
                hret = comm.drain(channel);
                if (hret != 0) {
                    ret = 404;  // 库自身超时/通道异常——E3 的判决信号
                    forensic = static_cast<uint64_t>(static_cast<uint32_t>(hret));
                }
            }
            cLoop = GetSystemCycle() - t0;
            // 库写 WQE 取证：Commit 后 ld_dev 设备读环首 2 词（绕 L2 取真值——与手搓期望逐词 diff 的物料）
            if (ret == 0 || ret == 404) {
                rbRingW0 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(sqVa), 0);
                rbRingW1 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(sqVa + 8U), 0);
                rbWinW0 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(window), 0);
                rbWinW1 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(window + 8U), 0);
                lastHead0 = 0;
                lastNReg = 0;
            }
            postedCqe = (ret == 0) ? nRecords : 0;
        } else if (ret == 0) {
            uint64_t headVal = *headAddr;
            for (uint64_t base = 0; base < nRecords && ret == 0;) {
                const int64_t tLoop0 = GetSystemCycle();
                // ── 批切分：batchSize 上限 + 环回绕钳制（常规 WQE 不跨环尾）──
                uint32_t chunk = static_cast<uint32_t>((nRecords - base < batchSize) ? (nRecords - base) : batchSize);
                const uint32_t ringAvail = sqDepth - (WpHeadIdx(headVal) & sqMask);
                const uint32_t nRegMax = (ringAvail >= 3U) ? (ringAvail - 2U) : 0U;
                if (nRegMax == 0U) {
                    ret = 103;  // 环深度容不下最小批
                    break;
                }
                if (chunk > nRegMax + 1U) {
                    chunk = nRegMax + 1U;
                }
                const uint32_t nReg = chunk - 1U;
                const uint32_t head0 = WpHeadIdx(headVal);

                // ── 预留（失败 → 先回收未决 CQE 再重试，镜像 reserve_post 逐 CQE 释放）──
                bool reserved = false;
                for (uint32_t guard = 0; guard < 1024 && ret == 0; ++guard) {
                    reserved = WpTryReserve(headAddrVal, tailAddrVal, sqDepth, nReg + 2U, chunk, headVal, dbgHeadRd,
                                            dbgTailRd);
                    if (reserved) {
                        break;
                    }
                    const uint32_t pending = WpWqeCnt(headVal) - cqConsume;
                    if (pending == 0U) {
                        ret = 701;  // 无未决可回收却预留失败——计数异常
                        break;
                    }
                    ret = WpPollOne(cqVa, cqeSize, cqDepth, cqMask, sqDepth, sqMask, cqConsume, sqTail, forensic);
                }
                if (ret == 0 && !reserved) {
                    ret = 201;  // 预留重试耗尽
                    break;
                }
                if (ret != 0) {
                    break;
                }

                // ── S2 构造（标量 KISS）：nReg 条常规 WQE + 边界 WQE 窗口镜像 ──
                const int64_t tC0 = GetSystemCycle();
                for (uint32_t i = 0; i < nReg; ++i) {
                    const uint64_t rec = base + i;
                    const uint32_t cur = head0 + i;
                    const uint64_t owner = ((cur & sqDepth) == 0U) ? 1ULL : 0ULL;
                    // word0 镜像库 ring 形态：bb_idx 不写（引擎从门铃值学 head——E3 回读
                    // 实测库 w0 低 16 位=0）；flag=0x2d（库默认 READ 配置实测值）
                    wqe(i * 8U + 0U) = (static_cast<uint64_t>(WP_WQE_FLAG) << 16U) | (1ULL << 28U) | (1ULL << 29U) |
                                        (owner << 31U) | (static_cast<uint64_t>(WP_OP_READ) << 40U);
                    wqe(i * 8U + 1U) = word1Reg;
                    wqe(i * 8U + 2U) = eidL;
                    wqe(i * 8U + 3U) = eidH;
                    wqe(i * 8U + 4U) = remoteTokenValue;
                    wqe(i * 8U + 5U) = remoteBase + rec * recBytes;  // read 源（远端）
                    wqe(i * 8U + 6U) = recBytes;                     // SGE：len（token_id 高 32 位为 0）
                    wqe(i * 8U + 7U) = localBase + rec * recBytes;   // read 目的（本端）
                }
                {
                    // 边界 WQE：2-SGE 拆分形态（SQE 6 词 + SGE1 2 词 + SGE2 2 词 + 零尾 6 词 = 128B 窗口镜像）
                    const uint64_t rec = base + nReg;
                    const uint32_t cur = head0 + nReg;  // 环账面起始（占 2BB，只写窗口不写环）
                    const uint64_t owner = ((cur & sqDepth) == 0U) ? 1ULL : 0ULL;
                    const uint32_t len1 = static_cast<uint32_t>(recBytes / 2U);
                    const uint32_t len2 = static_cast<uint32_t>(recBytes - len1);
                    const uint64_t dst = localBase + rec * recBytes;
                    win(0) = (static_cast<uint64_t>(WP_WQE_FLAG) << 16U) | (1ULL << 28U) |
                             (1ULL << 29U) | (owner << 31U) | (static_cast<uint64_t>(WP_OP_READ) << 40U);
                    win(1) = word1Bnd;
                    win(2) = eidL;
                    win(3) = eidH;
                    win(4) = remoteTokenValue;
                    win(5) = remoteBase + rec * recBytes;
                    win(6) = len1;
                    win(7) = dst;
                    win(8) = len2;
                    win(9) = dst + len1;
                    for (uint32_t w = 10U; w < 16U; ++w) {
                        win(w) = 0;
                    }
                    // 取证现场：本批 head0 / 边界 word0 / nReg / head 状态
                    lastHeadVal = headVal;
                    lastCqConsume = cqConsume;
                    lastHead0 = head0;
                    lastWinW0 = win(0);
                    lastNReg = nReg;
                    expRingW0 = wqe(0);  // 环首 WQE word0 期望（内核侧实际构造值）
                    // mode 2：边界 WQE 实体落环（引擎扫环槽 [old,new)，窗口那套不再需要）
                    if (bellMode == 2U) {
                        for (uint32_t w = 0; w < 16U; ++w) {
                            wqe(nReg * 8U + w) = win(w);
                        }
                    }
                }
                const int64_t tC1 = GetSystemCycle();

                // ── S3 出货：整批 → SQ 环 ──
                //   mode 2（E1 单变量实验）：asc_copy_ub2gm_align + NOTALLOC_CLEAN——lib AIV
                //     路径同款原语（:752）——写穿/不驻 L2，引擎取指可见。DataCopy 的
                //     allocate-L2 形态疑为 501 根因（CPU 冷读经 L2 一致故 MATCH，引擎读
                //     HBM 得零）。栅栏对 = lib sync_action<PIPE_S,PIPE_MTE3>/<PIPE_MTE3,PIPE_S> 镜像。
                //   mode 0/1：DataCopy（历史负对照保留）。
                if (bellMode == 2U) {
                    const uint32_t shipBytes = (nReg * 8U + 16U) * 8U;
                    SetFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
                    WaitFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
                    asc_copy_ub2gm_align(reinterpret_cast<__gm__ uint8_t *>(sqVa + wqeSize * (head0 & sqMask)),
                                         reinterpret_cast<__ubuf__ uint8_t *>(wqe.GetPhyAddr()), 1, shipBytes,
                                         asc_store_l2_cache_mode::NOTALLOC_CLEAN, 0, 0);
                    SetFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                    WaitFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                } else if (nReg > 0U) {
                    GlobalTensor<uint64_t> sqGm;
                    sqGm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(sqVa + wqeSize * (head0 & sqMask)),
                                          nReg * 8U);
                    SetFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
                    WaitFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
                    DataCopy(sqGm, wqe, nReg * 8U);
                    SetFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                    WaitFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                }
                const int64_t tS1 = GetSystemCycle();

                // ── S4 门铃 ──
                //   mode 2（经典 AIV 路径，asccomm_aiv_urma.h:685-695 commit_impl 同款）：
                //     新 head 直写 dbVa 寄存器（st_dev 32 位设备写）——SIMT 的 128B DWQE 窗口
                //     拷贝只是"没有标量寄存器写"时的补偿路径（simt_urma_def.h:31-32），经典
                //     内核的正门铃就是这一行。S3 末尾的 MTE3_S 等待已保证环写完成可见。
                //   mode 0（MTE3 窗口）：双段拷贝（历史负对照）。
                //   mode 1（标量 posted store 窗口）：lib ring_batch_dwqe 落词序镜像（历史负对照）。
                if (bellMode == 2U) {
                    st_dev(head0 + nReg + 2U, reinterpret_cast<__gm__ uint32_t *>(dbVa), 0);
                } else if (bellMode == 0U) {
                    GlobalTensor<uint64_t> winPgm;
                    winPgm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(window + 32U), 12U);
                    GlobalTensor<uint64_t> winHgm;
                    winHgm.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(window), 4U);
                    SetFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
                    WaitFlag<HardEvent::S_MTE3>(EVT_S_MTE3);
                    DataCopy(winPgm, win[4], 12U);
                    SetFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                    WaitFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                    DataCopy(winHgm, win[0], 4U);
                    SetFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                    WaitFlag<HardEvent::MTE3_S>(EVT_MTE3_S);
                } else {
                    volatile uint64_t *winPgm = reinterpret_cast<volatile uint64_t *>(window);
                    for (int32_t w = 15; w >= 2; --w) {
                        winPgm[w] = win(static_cast<uint32_t>(w));
                    }
                    winPgm[1] = win(1);
                    winPgm[0] = win(0);  // 头域 word0 最后落——引擎触发点
                    dsb(mem_dsb_t::DSB_ALL);
                }
                const int64_t tB1 = GetSystemCycle();

                // ── 取证回读（判写落地）：ld_dev 设备读绕 L2——引擎/内存视角真值
                //   （volatile 冷读只证明 CPU 侧可见，CQE 根因教训后一律用设备读）──
                {
                    rbRingW0 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(sqVa + wqeSize * (head0 & sqMask)), 0);
                    rbRingW1 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(sqVa + wqeSize * (head0 & sqMask) + 8U), 0);
                    rbWinW0 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(window), 0);
                    rbWinW1 = ld_dev(reinterpret_cast<__gm__ uint64_t *>(window + 8U), 0);
                }

                // ── S5 回收：消费本批 chunk 个 CQE，返还信用 ──
                for (uint32_t c = 0; c < chunk && ret == 0; ++c) {
                    ret = WpPollOne(cqVa, cqeSize, cqDepth, cqMask, sqDepth, sqMask, cqConsume, sqTail, forensic);
                }
                if (ret == 0) {
                    // CQ 门铃信用返还（经典路径 :972 同款——cqDb 在 MMIO 寄存器族，st_dev 直写）
                    st_dev(cqConsume & 0xFFFFFFU, reinterpret_cast<__gm__ uint32_t *>(cqDbVa), 0);
                    *tailAddr = sqTail;             // 生产者私有账面（同核自读可见）
                }
                const int64_t tP1 = GetSystemCycle();

                if (ret == 0) {
                    cConstr += tC1 - tC0;
                    cShip += tS1 - tC1;
                    cBell += tB1 - tS1;
                    cPoll += tP1 - tB1;
                    postedCqe += chunk;
                    ++doneBatches;
                    base += chunk;
                    cLoop += GetSystemCycle() - tLoop0;
                }
            }
        }

        // ── 状态页终值 + 整页写回 ──
        st(0) = (ret == 0) ? 0 : (WP_STATUS_FAIL_BASE + static_cast<uint64_t>(ret));
        st(4) = static_cast<uint64_t>(cConstr);
        st(5) = static_cast<uint64_t>(cShip);
        st(6) = static_cast<uint64_t>(cBell);
        st(7) = static_cast<uint64_t>(cPoll);
        st(8) = static_cast<uint64_t>(cLoop);
        st(9) = nRecords;
        st(10) = doneBatches;
        st(11) = postedCqe;
        st(12) = static_cast<uint64_t>(sqTail);
        st(14) = forensic;
        st(15) = 0;
        // ── 取证页（word 16 起）：六地址 + 末次批现场，host 据此 D2H dump ──
        st(16) = WP_FORENSIC_MAGIC;
        st(17) = sqVa;
        st(18) = window;
        st(19) = dbVa;
        st(20) = cqVa;
        st(21) = sqCtx->contextInfo.ubJfs.headAddr;
        st(22) = sqCtx->contextInfo.ubJfs.tailAddr;
        st(23) = cqCtx->contextInfo.ubJfc.dbVa;
        st(24) = cqCtx->contextInfo.ubJfc.tailAddr;
        st(25) = lastHeadVal;
        st(26) = static_cast<uint64_t>(lastCqConsume);
        st(27) = static_cast<uint64_t>(lastHead0);
        st(28) = lastWinW0;
        st(29) = static_cast<uint64_t>(lastNReg);
        st(30) = 0;
        st(31) = 0;
        // ── 回读页（word 32 起）：MTE3/标量写落地判别 ──
        st(32) = rbRingW0;
        st(33) = rbRingW1;
        st(34) = rbWinW0;
        st(35) = rbWinW1;
        st(36) = expRingW0;  // 环首 WQE word0 期望（内核侧实际构造值）
        st(37) = bellMode;
        st(38) = dbgHeadRd;  // 末次 reserve 的 head 计数器原始读回（批 2 停摆诊断）
        st(39) = static_cast<uint64_t>(dbgTailRd);  // 末次 reserve 的 tail 计数器原始读回
        WpFlushStatus(st, stGm);
    }
    WpKernelEpilogue();
}
