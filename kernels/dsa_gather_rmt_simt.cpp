/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_gather_rmt：批量回源读（SIMT 单一模型）。按 miss_mask 逐记录从远端内存池
 * 读取 per-token 记录（kv‖rope 拼接单条），URMA 单边读直写本端 resident 物理块池。
 *
 * 执行模型：__global__ __aicore__ 入口按核均分 pair（request × query 槽位），
 * 每核 cce::async_invoke 起 512-lane 协作组驱动本核全部通道（多段路由 Plan B：
 * 每核 nCh ≤ 8 个独立 endpoint 各一通道，实体平铺表 [core*nCh+c]、句柄在实体
 * offset 0 原位；轮次按 r mod nCh 条纹分派，每通道独立批上下文/在途界护/收尾
 * drain）。
 *
 * chunk 两相结构（workspace 动态容量，逐 chunk 复用）：
 *   准备段：lane 各扫本核 pair 区间的连续子块——计数遍（mask）→ rank0 前缀 →
 *   解析遍（查表 + 三层校验）只写命中成功项 {dst, blkOff=(blk<<32|off),
 *   pairLen=(p<<32|len)}（失败零写——段内天然紧凑，无空洞/哨兵）→ 实际数二次
 *   前缀 → 扁平化（cBase 与 mask 前缀错位时各 lane 段内平移，常态零成本）。
 *   轮次段（滚动流水）：每 lane 每轮 K=DSA_SIMT_K_WQES 条连续 read_nbi（src 由
 *   blkOff 就地展开；K 加深把按轮固定成本 ÷K 摊薄）→ 每轮一次组批发布（轮 r →
 *   通道 r mod nCh 条纹——各通道 SQ/门铃/引擎独立）；每通道在途达界护（4096
 *   WQE/通道）由 rank0 单 lane drain、全员停等（停等期其余通道引擎消化各自
 *   在途）；收尾逐通道 drain；队满兜底：rank0 drain 本轮通道释放后整组重试一
 *   次。尾轮以重复末条目补齐（幂等重读，计数不含）。
 *
 * 边界 CQE（fork asccomm_src）：组内仅 publisher lane 的 WQE 产 CQE——完成面
 * CQE 计数 = 轮数（32768 条 → 32 个 CQE），逐 WQE ~350ns 的完成消费税被摊薄
 * 1024×；有序完成保证边界 CQE 落地即前序 WQE 全完成。错误语义：引擎侧失败退
 * 化为轮边界超时可见（drain MAX_CQ_RETRY → 0x5xx）。
 *
 * 寻址与校验：源 = pool_entry 两跳（batch 行 → 稳定池行 → 源物理块），目标 =
 * slot 一跳；三层校验（索引非负 / 逻辑块不越表宽 / 物理块不越池）+ miss_mask
 * 唯一闸门，全部在 AIV 完成，非法或未命中的 pair 零搬运、不报错。
 *
 * 状态页协议见 common/dsa_rmt_types.h（严格兼容：入口 E1 活性回声为瞬态，VF
 * 置 E2，轮次全过置 E3，提交完成置 E4，终态 word0=(1<<32)|errCode、
 * word1=搬运记录数）。
 * 错误码：0x2xx=read_nbi（[16:24]=通信库返回码；低位=pair 序）、0x4xx=batch_commit、
 * 0x5xx=drain（[16:24]=通信库返回码）。
 */

#include "kernel_common.h"

#include "simt_api/asc_simt.h"
#include "simt_api/cooperative_groups.h"

#include "asccomm/asccomm_simt.h"

namespace {

constexpr uint32_t DSA_SIMT_LANES = 512;          // 组宽（512 实测压制 1024：N=1/2/4 三点 +8.3%/+18%/+30%——
                                                  // 固定成本随 lane 宽超线性（屏障汇合/尾延迟）+ 每 lane 寄存器
                                                  // 预算翻倍；历史微基准存档：1024 lane 23.3ns/请求、128 lane 46.8）
constexpr uint32_t DSA_SIMT_K_WQES = 2;           // K 加深：每 lane 每轮连续发射的 WQE 数。按轮固定成本
                                                  // （规划/5 屏障/门铃/volatile 读）摊薄 ×K；512×K=2 与旧
                                                  // 1024-lane 单条同每轮发射数，另收窄屏障之利
constexpr uint32_t DSA_SIMT_ROUND_ITEMS = DSA_SIMT_LANES * DSA_SIMT_K_WQES;  // 每轮发射总数（条纹/界护/轮号单位）
constexpr uint32_t DSA_SIMT_DRAIN_LIMIT = 4096;   // 每通道在途界护：该通道已提交未 drain 的 WQE 数（提交
                                                  // 速率 > 引擎消化，界护防饿死断流与 SQ 溢出；每轮
                                                  // LANES×K+1 BB，每通道 4 轮 ≈ 4100 BB < jetty sqDepth 8192 留
                                                  // 余量——多通道下各通道独立计数互不挤占）
constexpr uint32_t DSA_SIMT_MAX_CHANNELS = 8;      // 每核通道槽上限（与实体扩展槽/host 上限三方对齐）
constexpr uint32_t DSA_SIMT_BATCH_CTX_BYTES = 256; // 每通道批上下文 UB 工作区（make_batch_handle 需求）
// 清单布局常量与 python/host 三端同源（common/dsa_rmt_types.h）：
// slice = ctx 区(256B) + 清单(listEntries × 24B)

// GM 工作清单条目（解析完成态；blkOff = (srcBlk << 32) | srcOff）
struct SimtEntry {
    uint64_t dst;      // 本端目标地址
    uint64_t blkOff;   // (源物理块号 << 32) | 块内记录偏移（投递时就地展开 src）
    uint64_t pairLen;  // (pairIdx << 32) | 记录字节数
};

// 命中解析（GM 表直读，语义同直读路径）：失败返回 false（零写零搬运）
__simt_callee__ inline bool DsaSimtResolveHit(const __gm__ SimtGatherCtx *ctx, uint64_t pair, int32_t token,
                                               int32_t slot, uint64_t &blkOut, uint64_t &dstOut)
{
    if (token < 0 || slot < 0) {
        return false;
    }
    const uint32_t reqId = static_cast<uint32_t>(pair / ctx->queryCount);
    const __gm__ int32_t *poolIdxTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->poolIdx);
    const int32_t poolEntry = poolIdxTbl[reqId];
    if (poolEntry < 0 || static_cast<uint32_t>(poolEntry) >= ctx->hostPoolCap) {
        return false;
    }
    const uint32_t srcLogical = static_cast<uint32_t>(token) >> ctx->bsShift;
    const uint32_t srcOff = static_cast<uint32_t>(token) & ctx->bsMask;
    const uint32_t dstLogical = static_cast<uint32_t>(slot) >> ctx->bsShift;
    const uint32_t dstOff = static_cast<uint32_t>(slot) & ctx->bsMask;
    if (srcLogical >= ctx->hostTblW || dstLogical >= ctx->resTblW) {
        return false;
    }
    const __gm__ int32_t *hostTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->hostTbl);
    const int32_t srcBlk = hostTbl[static_cast<uint64_t>(poolEntry) * ctx->hostTblW + srcLogical];
    const __gm__ int32_t *resTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->resTbl);
    const int32_t dstBlk = resTbl[static_cast<uint64_t>(reqId) * ctx->resTblW + dstLogical];
    if (srcBlk < 0 || static_cast<uint32_t>(srcBlk) >= ctx->hostBlkNum || dstBlk < 0 ||
        static_cast<uint32_t>(dstBlk) >= ctx->resBlkNum) {
        return false;
    }
    blkOut = (static_cast<uint64_t>(static_cast<uint32_t>(srcBlk)) << 32) | srcOff;
    dstOut = ctx->residentKv + ((static_cast<uint64_t>(dstBlk) << ctx->bsShift) + dstOff) * ctx->kvRecBytes;
    return true;
}

// 现构短命批句柄（调用即弃）：context 恒 = batchBuf + h×CTX（make_batch_handle 写入
// 位，同一算术重推导）；rank/size 为组常量。长命 per-lane 状态只存纯 u64 通道值——
// __ubuf__* 指针与 u32 字段不进跨屏障长命数组（寄存器压力回落旧内核量级，杜绝库共享
// 域被编译器寄存器缓存跨 group.sync() 复用的土壤）
__simt_callee__ inline asc::simt::ubc_ctp_batch_handle DsaSimtBatchHandle(uint64_t channel, uint32_t h,
                                                                           __ubuf__ uint8_t *batchBuf,
                                                                           uint32_t rank)
{
    asc::simt::ubc_ctp_batch_handle bh;
    bh.channel = channel;
    bh.context = reinterpret_cast<__ubuf__ uint64_t *>(batchBuf + h * DSA_SIMT_BATCH_CTX_BYTES);
    bh.group_rank = rank;
    bh.group_size = DSA_SIMT_LANES;
    return bh;
}

__simt_vf__ __launch_bounds__(DSA_SIMT_LANES) inline void DsaGatherRmtVf(
    const __gm__ SimtGatherCtx *ctx, __gm__ uint8_t *listBase, __gm__ uint64_t *statusSlot,
    const __gm__ uint64_t *mcCore, uint64_t pairBegin, uint64_t pairEnd, __ubuf__ uint8_t *batchBuf,
    __ubuf__ uint32_t *counts, __ubuf__ uint64_t *errState)
{
    auto group = cooperative_groups::this_thread_block();
    const uint32_t rank = static_cast<uint32_t>(group.thread_rank());

    __gm__ SimtEntry *list = reinterpret_cast<__gm__ SimtEntry *>(listBase);
    const __gm__ int32_t *topkTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->topk);
    const __gm__ int32_t *slotsTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->slots);
    const __gm__ int32_t *maskTbl = reinterpret_cast<const __gm__ int32_t *>(ctx->mask);
    const __gm__ int64_t *kvAddrTbl = reinterpret_cast<const __gm__ int64_t *>(ctx->kvAddr);

    if (rank == 0) {
        errState[0] = 0;  // 终态错误码（rank0 写，chunk 间经 sync 全员可见）
        errState[1] = 0;  // drain 状态中转
        statusSlot[0] = DSA_RMT_STAGE_INIT_OK;
    }
    group.sync();

    asc::simt::asccomm<> ac;
    uint64_t errCode = 0;
    uint64_t copied = 0;    // rank0 累计：真实命中记录数（不含补齐）
    uint32_t committed[DSA_SIMT_MAX_CHANNELS] = {0};  // 各通道在途 WQE 数（各 lane 本地同构，跨 chunk 累计）
    int32_t initStatus = ac.init(nullptr, 0);
    if (initStatus != 0) {
        if (rank == 0) {
            statusSlot[1] = 0;
            statusSlot[0] = (1ULL << 32) | (0x2FF + (static_cast<uint64_t>(static_cast<uint32_t>(initStatus)) << 16));
            asc_threadfence();
        }
        return;
    }

    // 多段路由（Plan B）：mcCore = 本核实体切片（平铺表 [core*nCh + c]，每实体恒
    // 1 通道——句柄在实体 offset 0 原位，与 scatter 读法同构）；通道数由 ctx 携带
    // （host 预置 nChannels）。句柄瘦身：长命 per-lane 状态只存纯 u64 通道值
    // （channelsCache）；context 恒可由 batchBuf+h×256 推导、rank/size 为组常量——
    // 调用时经 DsaSimtBatchHandle 现构短命句柄（见其注释）
    const uint32_t nChRaw = ctx->nChannels;
    const uint32_t nCh = nChRaw < 1U ? 1U : (nChRaw > DSA_SIMT_MAX_CHANNELS ? DSA_SIMT_MAX_CHANNELS : nChRaw);
    uint64_t channelsCache[DSA_SIMT_MAX_CHANNELS] = {0};
    for (uint32_t c = 0; c < nCh; ++c) {
        const uint64_t channel = *reinterpret_cast<const __gm__ uint64_t *>(mcCore[c]);  // 实体 offset 0
        const asc::simt::ubc_ctp_batch_handle mk = ac.make_batch_handle(
            channel, batchBuf + c * DSA_SIMT_BATCH_CTX_BYTES, DSA_SIMT_BATCH_CTX_BYTES, group);
        channelsCache[c] = mk.channel;
    }
    // 取证（rank0，状态页空闲字 [2..7]——协议只写 [0]/[1]）：w2 = 存活标记（CTX 字节
    // 数）；w3..w7 由 0x200 失败分支在失败时刻补齐
    if (rank == 0) {
        statusSlot[2] = DSA_SIMT_BATCH_CTX_BYTES;
        asc_threadfence();
    }

    for (uint64_t chunkStart = pairBegin; chunkStart < pairEnd && errCode == 0;) {
        const uint64_t chunkEnd =
            (chunkStart + ctx->listEntries < pairEnd) ? chunkStart + ctx->listEntries : pairEnd;
        const uint64_t chunkPairs = chunkEnd - chunkStart;

        // 计数遍：lane 各扫连续子块（行 locality 私有）
        const uint64_t laneBlk = (chunkPairs + DSA_SIMT_LANES - 1) / DSA_SIMT_LANES;
        const uint64_t lo = chunkStart + static_cast<uint64_t>(rank) * laneBlk;
        const uint64_t hi = (lo + laneBlk < chunkEnd) ? lo + laneBlk : chunkEnd;
        uint32_t cnt = 0;
        for (uint64_t p = lo; p < hi; ++p) {
            if (maskTbl[p] != 0) {
                ++cnt;
            }
        }
        counts[rank] = cnt;
        group.sync();
        if (rank == 0) {  // 前缀（就地覆写为偏移），counts[LANES] = 总命中
            uint32_t sum = 0;
            for (uint32_t i = 0; i < DSA_SIMT_LANES; ++i) {
                const uint32_t c = counts[i];
                counts[i] = sum;
                sum += c;
            }
            counts[DSA_SIMT_LANES] = sum;
        }
        group.sync();
        const uint32_t jBegin = counts[rank];
        const uint32_t jEnd = (rank + 1 < DSA_SIMT_LANES) ? counts[rank + 1] : counts[DSA_SIMT_LANES];

        // 解析遍：命中项查表解析，仅写成功项（段内天然紧凑——失败零写零搬运，
        // 无空洞无哨兵）；实际数入 counts 第二区
        uint32_t j = jBegin;
        for (uint64_t p = lo; p < hi; ++p) {
            if (maskTbl[p] == 0) {
                continue;
            }
            uint64_t blkOff = 0;
            uint64_t dst = 0;
            if (DsaSimtResolveHit(ctx, p, topkTbl[p], slotsTbl[p], blkOff, dst)) {
                list[j].dst = dst;
                list[j].blkOff = blkOff;
                list[j].pairLen = (p << 32) | ctx->kvRecBytes;
                ++j;
            }
        }
        counts[DSA_SIMT_LANES + 1 + rank] = j - jBegin;
        group.sync();
        if (rank == 0) {  // 实际数前缀（就地覆写为扁平基址），counts[2*LANES+1] = 实际总数
            uint32_t sum = 0;
            for (uint32_t i = 0; i < DSA_SIMT_LANES; ++i) {
                const uint32_t c = counts[DSA_SIMT_LANES + 1 + i];
                counts[DSA_SIMT_LANES + 1 + i] = sum;
                sum += c;
            }
            counts[2 * DSA_SIMT_LANES + 1] = sum;
        }
        group.sync();
        const uint32_t cBase = counts[DSA_SIMT_LANES + 1 + rank];
        const uint32_t realCnt = j - jBegin;
        if (cBase != jBegin) {
            // 扁平化：失败致错位时各 lane 段内左移（升序索引下行复制安全；目标区
            // 仅覆盖陈旧/未写区，不与他 lane 活动源重叠——cBase 前缀单调保证）
            for (uint32_t i = 0; i < realCnt; ++i) {
                list[cBase + i].dst = list[jBegin + i].dst;
                list[cBase + i].blkOff = list[jBegin + i].blkOff;
                list[cBase + i].pairLen = list[jBegin + i].pairLen;
            }
        }
        group.sync();  // 无条件屏障（分支内同步遇发散死锁）
        const uint32_t realTotal = counts[2 * DSA_SIMT_LANES + 1];

        if (realTotal > 0) {
            // 轮次段（滚动流水）：每轮一次发布（轮 r → 通道 r mod nCh 条纹），每通道
            // 独立在途界护：rank0 drain、全员停等。K 加深：每 lane 每轮 K 条连续条目
            // 经 asccomm_simt_read_nbi_multi 一次发射（fork：单 plan/单屏障对/单 commit
            // 覆盖整轮 LANES×K 条），条目按 lane 分段连续（idx = base + rank×K + k）
            const uint32_t total = (realTotal + DSA_SIMT_ROUND_ITEMS - 1) / DSA_SIMT_ROUND_ITEMS * DSA_SIMT_ROUND_ITEMS;
            bool failed = false;
            for (uint32_t base = 0; base < total && !failed; base += DSA_SIMT_ROUND_ITEMS) {
                const uint32_t h = (base / DSA_SIMT_ROUND_ITEMS) % nCh;  // 本轮目标通道
                asc::simt::ubc_ctp_batch_handle bh = DsaSimtBatchHandle(channelsCache[h], h, batchBuf, rank);
                asc::simt::asccomm_simt_multi_items<DSA_SIMT_K_WQES> items;
#pragma unroll
                for (uint32_t k = 0; k < DSA_SIMT_K_WQES; ++k) {
                    const uint32_t idx = base + rank * DSA_SIMT_K_WQES + k;
                    const uint32_t ci = (idx < realTotal) ? idx : realTotal - 1;  // 尾轮幂等补齐
                    const uint64_t eDst = list[ci].dst;
                    const uint64_t eBlkOff = list[ci].blkOff;
                    const uint64_t eLen = list[ci].pairLen & 0xFFFFFFFFULL;
                    const uint64_t eSrc = static_cast<uint64_t>(kvAddrTbl[eBlkOff >> 32]) +
                                          (eBlkOff & 0xFFFFFFFFULL) * ctx->kvRecBytes;
                    items.dsts[k] = eDst;
                    items.srcs[k] = eSrc;
                    items.lens[k] = static_cast<uint32_t>(eLen);
                }
                int32_t st = asc::simt::asccomm_simt_read_nbi_multi<DSA_SIMT_K_WQES>(bh, items, group);
                if (st != 0) {
                    // 队满兜底（界护收紧后不应触发）：rank0 drain 本轮通道释放 SQ 后整组重试一次
                    if (rank == 0) {
                        errState[1] = static_cast<uint64_t>(static_cast<int64_t>(ac.drain(bh)));
                    }
                    group.sync();
                    const int32_t ds = static_cast<int32_t>(static_cast<int64_t>(errState[1]));
                    if (ds != 0) {
                        if (rank == 0) {
                            errState[0] = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                        }
                        failed = true;
                        break;
                    }
                    committed[h] = 0;
                    st = asc::simt::asccomm_simt_read_nbi_multi<DSA_SIMT_K_WQES>(bh, items, group);
                }
                if (st != 0) {
                    if (rank == 0) {
                        // 低位字节 = 失败轮次（原 pair 序 mod 256 歧义大，轮号判别力强）
                        errState[0] = 0x200 + ((base / DSA_SIMT_ROUND_ITEMS) & 0xFF) +
                                      (static_cast<uint64_t>(static_cast<uint32_t>(st)) << 16);
                        // 取证：失败时刻快照。判读基准——w3 为推导式 context 指针（__ubuf__*
                        // 转 u64 多为伪影，仅作记录）；w4 高低 32 位应为 {0, 512}；w5 应为
                        // {sq_depth, cq_depth}（垃圾=UB 区异常）；w6 高位 0xffffffff=预留失败
                        // 常态，低位 item_bb：0=首轮即败，1=先前轮成功后败；w7=缓存尾
                        statusSlot[3] = reinterpret_cast<uint64_t>(bh.context);
                        statusSlot[4] = (static_cast<uint64_t>(bh.group_rank) << 32) | bh.group_size;
                        const __ubuf__ asc::simt::asccomm_simt_batch_static_context *fc =
                            reinterpret_cast<const __ubuf__ asc::simt::asccomm_simt_batch_static_context *>(
                                bh.context);
                        statusSlot[5] = (static_cast<uint64_t>(fc->sq_depth) << 32) | fc->cq_depth;
                        statusSlot[6] = (static_cast<uint64_t>(static_cast<uint32_t>(fc->reservation_status))
                                         << 32) |
                                        fc->item_bb;
                        statusSlot[7] = (static_cast<uint64_t>(fc->cached_sq_tail) << 32) | fc->cached_cq_tail;
                        asc_threadfence();
                    }
                    failed = true;
                    break;
                }
                // 每轮立即发布（滚动门铃；边界 CQE 模式下该通道完成面每轮仅 1 个 CQE）
                const int32_t cs = ac.batch_commit(bh, group);
                if (cs != 0) {
                    if (rank == 0) {
                        errState[0] = 0x400 + (static_cast<uint64_t>(static_cast<uint32_t>(cs)) & 0xFFFFFF);
                    }
                    failed = true;
                    break;
                }
                committed[h] += DSA_SIMT_ROUND_ITEMS;
                if (committed[h] >= DSA_SIMT_DRAIN_LIMIT) {
                    // 该通道在途界护：rank0 单 lane drain（契约：单 lane 且全体发帖已返回），
                    // 其余 lane 停等——停等期其余通道引擎消化各自在途
                    if (rank == 0) {
                        errState[1] = static_cast<uint64_t>(static_cast<int64_t>(ac.drain(bh)));
                    }
                    group.sync();
                    const int32_t ds = static_cast<int32_t>(static_cast<int64_t>(errState[1]));
                    if (ds != 0) {
                        if (rank == 0) {
                            errState[0] = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                        }
                        failed = true;
                        break;
                    }
                    committed[h] = 0;
                }
            }
            if (!failed && rank == 0) {
                copied += realTotal;
            }
        }
        group.sync();
        errCode = errState[0];  // sync 后读（失败路径的 UB 写经屏障全员可见）
        chunkStart = chunkEnd;
    }

    if (rank == 0) {
        if (errCode == 0) {
            statusSlot[0] = DSA_RMT_STAGE_QUEUE_OK;
            for (uint32_t c = 0; c < nCh && errCode == 0; ++c) {
                // 逐通道收尾 drain（空通道 poll 秒回：tail==expect 即成功，安全）
                asc::simt::ubc_ctp_batch_handle bh = DsaSimtBatchHandle(channelsCache[c], c, batchBuf, rank);
                const int32_t ds = ac.drain(bh);
                if (ds != 0) {
                    errCode = 0x500 + (static_cast<uint64_t>(static_cast<uint32_t>(ds)) & 0xFFFFFF);
                }
            }
        }
        if (errCode == 0) {
            statusSlot[0] = DSA_RMT_STAGE_COMMIT_OK;
            statusSlot[1] = copied;
        }
        statusSlot[0] = (1ULL << 32) | (errCode & 0xFFFFFFFF);
        asc_threadfence();
    }
}

}  // namespace

extern "C" __global__ __aicore__ void dsa_gather_rmt(
    uint64_t residentKv, uint64_t residentBlockTable, uint64_t hostBlockTable,
    uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots, uint64_t missMask,
    uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t statusGm,
    uint64_t workspace, uint32_t numRequests, uint32_t queryCount, uint32_t blockSize, uint32_t kvDim,
    uint32_t kvElemSize, uint32_t hostPoolCapacity, uint32_t hostTableWidth, uint32_t residentTableWidth,
    uint32_t hostBlkNum, uint32_t residentBlkNum)
{
    (void)rmtChannelIdx;  // 通道数经实体携带（多段路由）；per-record 段路由为后续项
    // 其余表指针/几何实参经 ctx 由 host 预置（见 workspace 头部），入口不再触碰
    (void)residentKv;
    (void)residentBlockTable;
    (void)hostBlockTable;
    (void)requestPoolIndices;
    (void)topkTokenPositions;
    (void)residentSlots;
    (void)missMask;
    (void)rmtKvAddr;
    (void)blockSize;
    (void)kvDim;
    (void)kvElemSize;
    (void)hostPoolCapacity;
    (void)hostTableWidth;
    (void)residentTableWidth;
    (void)hostBlkNum;
    (void)residentBlkNum;
    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreCount = GetBlockNum();
    const uint64_t pairCount = static_cast<uint64_t>(numRequests) * queryCount;
    const uint64_t pairsPerCore = pairCount / coreCount;
    const uint64_t tailCores = pairCount % coreCount;
    const uint64_t pairBegin =
        static_cast<uint64_t>(coreId) * pairsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t pairEnd = pairBegin + pairsPerCore + (coreId < tailCores ? 1 : 0);

    __gm__ uint64_t *statusSlot = reinterpret_cast<__gm__ uint64_t *>(statusGm + static_cast<uint64_t>(coreId) * 64);

    if (pairBegin >= pairEnd) {
        statusSlot[1] = 0;
        statusSlot[0] = 1ULL << 32;
        DsaRmtKernelEpilogue();
        return;
    }

    // slice 步长从 host 预置 ctx 推导（python/host/kernel 三端同源公式）
    const __gm__ SimtGatherCtx *ctx = reinterpret_cast<const __gm__ SimtGatherCtx *>(workspace);
    const __gm__ uint64_t *mcTbl = reinterpret_cast<const __gm__ uint64_t *>(rmtMultiChannels);
    // Plan B：平铺实体表 [core*nCh + c]（每实体恒 1 通道，句柄在 offset 0 原位）；
    // 本核切片基址传 VF（VF 经 ctx->nChannels 取通道数）
    const uint32_t nChRaw = ctx->nChannels;
    const uint32_t nCh = nChRaw < 1U ? 1U : (nChRaw > DSA_SIMT_MAX_CHANNELS ? DSA_SIMT_MAX_CHANNELS : nChRaw);
    const __gm__ uint64_t *mcCore = mcTbl + static_cast<uint64_t>(coreId) * nCh;
    const uint64_t sliceBytes = DSA_SIMT_CTX_BYTES + ctx->listEntries * DSA_SIMT_LIST_ENTRY_BYTES;
    __gm__ uint8_t *slice = reinterpret_cast<__gm__ uint8_t *>(workspace) + static_cast<uint64_t>(coreId) *
                                                                              sliceBytes;
    __gm__ uint8_t *listBase = slice + DSA_SIMT_CTX_BYTES;

    // 诊断回声（崩溃取证保险丝）：入口实收的 workspace 实参值 + 活性标记落状态页，
    // DSB 发布（host DMA 可读）。正常流程随后被 VF 的 E2/终态覆盖。
    statusSlot[1] = workspace;
    statusSlot[0] = DSA_RMT_STAGE_ENTRY_ALIVE;
    dsb(mem_dsb_t::DSB_DDR);

    alignas(128) __ubuf__ uint64_t batchBuffer[32 * DSA_SIMT_MAX_CHANNELS];
    alignas(16) __ubuf__ uint32_t counts[2 * DSA_SIMT_LANES + 2];
    alignas(16) __ubuf__ uint64_t errState[4];

    // ctx 为 host 预置（07 形态，workspace 头部 workspace+0，各核共享），VF 直读；
    // 入口不写 GM。ascendc 管线 dim3 版 asc_vf_call 被宏门控，直调编译器指定的
    // 正路 cce::async_invoke（与 simt_api 内部实现同构）
    cce::async_invoke<DsaGatherRmtVf>(dim3(DSA_SIMT_LANES),
                                      reinterpret_cast<const __gm__ SimtGatherCtx *>(workspace), listBase,
                                      statusSlot, mcCore, pairBegin, pairEnd,
                                      reinterpret_cast<__ubuf__ uint8_t *>(batchBuffer), counts, errState);
    DsaRmtKernelEpilogue();
}
