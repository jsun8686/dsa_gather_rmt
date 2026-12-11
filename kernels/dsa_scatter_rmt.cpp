/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_scatter_rmt：批量行流写。将本地 HBM 行流（[rowLo, rowLo + rowCnt) × layerNum 层）
 * 写入远端内存池；行 → 段映射核内直算（stripe 行交错），目的段基址经 segBaseTbl 表下发。
 *
 * 单次 launch 覆盖全部远端段（无逐段串行 launch）：行区间按核均分（尾核 +1），每核
 * 一条 multi_channel_handle（独立 Jetty/SQ），核间零依赖。
 * 搬运：asc::asccomm<UB_CTP> 批量 write_nbi（单 SGE WQE = 1 WQEBB，批量缓冲满 32 条
 * batch_commit，在途达 512 条界护 Drain，收尾一次 Drain）。get_handle_ref(chIdx=段号,
 * remoteAddr=dst) 解析远端注册缓冲，dst 须落在注册段内。条带聚合大 WQE（sg 变体）为
 * 预留优化项。批量接口无需 asccomm_init。
 * 错误码：0x2xx=行追加（编码行内偏移，[16:24]=通信库返回码）、0x4xx=batch_commit、
 *        0x5xx=drain（[16:24]=通信库返回码）。状态页协议见 common/dsa_rmt_types.h。
 */

#include "kernel_common.h"

namespace {

constexpr uint32_t DSA_RMT_BATCH_BUF_SIZE = 2048; // WQE 准备缓冲（字节），须小于 SQ 容量（impl 默认
                                                  // jetty sqDepth=8192，WQEBB 口径更宽）；32B 对齐
constexpr uint32_t DSA_RMT_BATCH_WQEBB_LIMIT = DSA_RMT_BATCH_BUF_SIZE / 64; // 单批提交 WQEBB 上限
                                                  // （单 SGE 批量 WQE 恰 1 WQEBB，追加计数达限
                                                  // 即 batch_commit）
constexpr uint32_t DSA_RMT_BATCH_DRAIN_LIMIT = 512; // 已提交未 Drain 的在途 WQEBB 阈值：impl 契约
                                                  // "多批 commit 后一次 Drain 由调用方保证 SQ/CQ
                                                  // 不溢出"，行总数无上界，触发即 Drain 界住在途
                                                  // ≤ 512+32

}  // namespace

// fatbin 纯设备编译（ascendc_fatbin_library）无 auto-gen 包装：host 层将参数结构体按字节
// memcpy 进参数块后 aclrtLaunchKernelWithHostArgs 下发，内核实参即参数块本身（不是指向
// 参数块的 GM 指针）。故入口签名与 DsaScatterRmtArgs 字段顺序/类型严格一致（尾置 reserved
// 不参与签名），体内重组为结构体后使用。
extern "C" __global__ __aicore__ void dsa_scatter_rmt(uint64_t mcTable, uint64_t segBaseTbl,
                                                      uint64_t srcLayer0Base, uint64_t srcLayerStride,
                                                      uint64_t status, uint32_t perLayerSegRows,
                                                      uint32_t rowBytes, uint32_t rowLo,
                                                      uint32_t rowCnt, uint32_t layerNum,
                                                      uint32_t stripeRows, uint32_t nodeNum)
{
    DsaScatterRmtArgs argsStorage{};
    argsStorage.mcTable = mcTable;
    argsStorage.segBaseTbl = segBaseTbl;
    argsStorage.srcLayer0Base = srcLayer0Base;
    argsStorage.srcLayerStride = srcLayerStride;
    argsStorage.status = status;
    argsStorage.perLayerSegRows = perLayerSegRows;
    argsStorage.rowBytes = rowBytes;
    argsStorage.rowLo = rowLo;
    argsStorage.rowCnt = rowCnt;
    argsStorage.layerNum = layerNum;
    argsStorage.stripeRows = stripeRows;
    argsStorage.nodeNum = nodeNum;
    const DsaScatterRmtArgs *args = &argsStorage;

    const uint32_t coreId = GetBlockIdx();
    const uint32_t coreCount = GetBlockNum();
    DsaRmtStatusWriter w;
    // 每核独占 64B 状态槽（整页 64B 刷出不跨槽）：状态槽区 = blockDim
    DsaRmtStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);

    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->mcTable);
    __gm__ int64_t *segBase = reinterpret_cast<__gm__ int64_t *>(args->segBaseTbl);

    // 行区间按核均分（尾核 +1；与 gather 的 pair 均分同一分法），核间零依赖
    const uint64_t rowCount = args->rowCnt;
    const uint64_t rowsPerCore = rowCount / coreCount;
    const uint64_t tailCores = rowCount % coreCount;
    const uint64_t coreRows = rowsPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t rowOff = static_cast<uint64_t>(coreId) * rowsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t rowBegin = args->rowLo + rowOff;
    const uint64_t rowEnd = rowBegin + coreRows;

    if (rowBegin >= rowEnd) {  // 无行归属：不触碰句柄直接成功收尾（免空批建 handle）
        DsaRmtStatusSet(w, 1, 0);
        DsaRmtStatusFinish(w, 0);
        DsaRmtKernelEpilogue();
        return;
    }

    // 每核一条 multi_channel_handle（独立 Jetty/SQ）；get_handle_ref 的 channel_idx =
    // 行归属段号（DsaRmtNodeOf 核内直算，无需路由表）
    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[DSA_RMT_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, DSA_RMT_BATCH_BUF_SIZE);

    uint32_t pending = 0;
    uint32_t committed = 0;  // 已提交未 Drain 的在途 WQEBB（阈值触发即 Drain，防 SQ/CQ 溢出）
    uint64_t queued = 0;
    for (uint32_t l = 0; l < args->layerNum; l++) {
        const uint64_t srcLayer = args->srcLayer0Base + static_cast<uint64_t>(l) * args->srcLayerStride;
        const uint64_t segLayer = static_cast<uint64_t>(l) * args->perLayerSegRows;
        for (uint64_t row = rowBegin; row < rowEnd; ++row) {
            const uint32_t seg = DsaRmtNodeOf(static_cast<uint32_t>(row), args->stripeRows, args->nodeNum);
            const uint32_t segRow = DsaRmtSegRowOf(static_cast<uint32_t>(row), args->stripeRows, args->nodeNum);
            // src 基址语义 = 本次调用区域的第 0 行（rowLo 相对寻址）：srcLayer0Base 指向
            // rowLo 对应行，片间基址偏移由 host 侧逐片重算下发，内核按 (row - rowLo) 相对寻址
            GM_ADDR src = reinterpret_cast<GM_ADDR>(srcLayer + (row - args->rowLo) * args->rowBytes);
            GM_ADDR dst = reinterpret_cast<GM_ADDR>(segBase[seg] + (segLayer + segRow) * args->rowBytes);
            auto &ref = asccomm.get_handle_ref(bh, seg, dst);  // 段路由 + 远端注册缓冲解析
            int32_t ret = asccomm.write_nbi(ref, dst, src, args->rowBytes);
            if (ret != asc::HCOMM_SUCCESS) {
                DsaRmtStatusFinish(w, 0x200 + ((l * args->rowCnt + static_cast<uint32_t>(row - args->rowLo)) & 0xFF) +
                                        (static_cast<uint64_t>(ret) << 16));
                DsaRmtKernelEpilogue();
                return;
            }
            queued++;
            if (++pending == DSA_RMT_BATCH_WQEBB_LIMIT) {
                ret = asccomm.batch_commit(bh);
                if (ret != asc::HCOMM_SUCCESS) {
                    DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                    DsaRmtKernelEpilogue();
                    return;
                }
                pending = 0;
                committed += DSA_RMT_BATCH_WQEBB_LIMIT;
                if (committed >= DSA_RMT_BATCH_DRAIN_LIMIT) {  // 在途界护（此时 preSqCnt==0，
                    // 满足 Drain 前置；行总数无上界，达阈值即 Drain）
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
    }
    DsaRmtStatusSet(w, 0, DSA_RMT_STAGE_QUEUE_OK);

    if (pending > 0) {  // 末批提交（Drain 要求 preSqCnt==0）
        int32_t ret = asccomm.batch_commit(bh);
        if (ret != asc::HCOMM_SUCCESS) {
            DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
            DsaRmtKernelEpilogue();
            return;
        }
    }
    DsaRmtStatusSet(w, 0, DSA_RMT_STAGE_COMMIT_OK);
    int32_t ret = queued > 0 ? asccomm.drain(bh) : asc::HCOMM_SUCCESS;  // 无行归属本核时无需等待
    DsaRmtStatusSet(w, 1, queued);  // word1 = 本核搬运行数
    DsaRmtStatusFinish(w, ret == asc::HCOMM_SUCCESS ? 0 : 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
    DsaRmtKernelEpilogue();
}
