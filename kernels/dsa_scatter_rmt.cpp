/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_scatter_rmt：本地 HBM 行流 → 远端段（批量写）。
 *
 * 一次 launch 覆盖全部远端段：行→段由 DsaRmtNodeOf 核内直算（stripe 行交错），
 * 目的段基址经 segBaseTbl 下发；行区间按核均分（尾核 +1），核间零依赖；每核
 * 持自己的 multi_channel_handle（独立 Jetty/SQ），核间提交物理隔离。
 *
 * 搬运：asc::asccomm<UB_CTP> 批量 write_nbi（单 SGE WQE = 1 WQEBB，批量缓冲达
 * 32 WQEBB 提交，在途达 512 界护 Drain，收尾单次 Drain）。
 * 错误码：0x2xx=行追加（xx=行内偏移，[16:24]=ret）、0x4xx=batch_commit、
 * 0x5xx=drain（[16:24]=ret）。
 */

#include "kvc_common.h"

namespace {

constexpr uint32_t SCATTER_BATCH_BUF_SIZE = 2048;   // WQE 准备缓冲（字节），32B 对齐
constexpr uint32_t SCATTER_BATCH_WQEBB_LIMIT = SCATTER_BATCH_BUF_SIZE / 64;  // 单批提交上限
constexpr uint32_t SCATTER_BATCH_DRAIN_LIMIT = 512; // 在途界护阈值

}  // namespace

// fatbin 纯设备编译路径（ascendc_fatbin_library）无 auto-gen 包装：kernel 实参就是
// host 参数块本身（HostArgs 显式链按结构体 8B 对齐补零 + 尾槽原样下发），签名与
// DsaScatterRmtArgs 字段顺序/类型严格一致，体内重组为结构体。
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
    DsaRmtStatusInit(w, args->status + static_cast<uint64_t>(coreId) * 64);  // 每核独立槽

    __gm__ uint64_t *mcTbl = reinterpret_cast<__gm__ uint64_t *>(args->mcTable);
    __gm__ int64_t *segBase = reinterpret_cast<__gm__ int64_t *>(args->segBaseTbl);

    // 行区间按核均分（尾核 +1），核间零依赖
    const uint64_t rowCount = args->rowCnt;
    const uint64_t rowsPerCore = rowCount / coreCount;
    const uint64_t tailCores = rowCount % coreCount;
    const uint64_t coreRows = rowsPerCore + (coreId < tailCores ? 1 : 0);
    const uint64_t rowOff =
        static_cast<uint64_t>(coreId) * rowsPerCore + (coreId < tailCores ? coreId : tailCores);
    const uint64_t rowBegin = args->rowLo + rowOff;
    const uint64_t rowEnd = rowBegin + coreRows;

    if (rowBegin >= rowEnd) {  // 无行归属：不触碰句柄直接成功收尾
        DsaRmtStatusSet(w, 1, 0);
        DsaRmtStatusFinish(w, 0);
        DsaRmtKernelEpilogue();
        return;
    }

    const asc::multi_channel_handle mc = static_cast<asc::multi_channel_handle>(mcTbl[coreId]);
    __ubuf__ uint8_t batchBuf[SCATTER_BATCH_BUF_SIZE];
    asc::asccomm<asc::COMM_PROTOCOL_UB_CTP> asccomm;
    auto bh = asccomm.make_batch_handle(mc, batchBuf, SCATTER_BATCH_BUF_SIZE);

    uint32_t pending = 0;
    uint32_t committed = 0;
    uint64_t queued = 0;  // 本核搬运行数（word1）
    for (uint32_t l = 0; l < args->layerNum; l++) {
        const uint64_t srcLayer = args->srcLayer0Base + static_cast<uint64_t>(l) * args->srcLayerStride;
        const uint64_t segLayer = static_cast<uint64_t>(l) * args->perLayerSegRows;
        for (uint64_t row = rowBegin; row < rowEnd; ++row) {
            const uint32_t seg = DsaRmtNodeOf(static_cast<uint32_t>(row), args->stripeRows, args->nodeNum);
            const uint32_t segRow = DsaRmtSegRowOf(static_cast<uint32_t>(row), args->stripeRows, args->nodeNum);
            // src 基址语义 = 本次调用区域的第 0 行（row_lo 相对寻址；分片写由 host
            // 平移片间 src 基址，层间 stride 不受行平移影响）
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
            if (++pending == SCATTER_BATCH_WQEBB_LIMIT) {
                ret = asccomm.batch_commit(bh);
                if (ret != asc::HCOMM_SUCCESS) {
                    DsaRmtStatusFinish(w, 0x400 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
                    DsaRmtKernelEpilogue();
                    return;
                }
                pending = 0;
                committed += SCATTER_BATCH_WQEBB_LIMIT;
                if (committed >= SCATTER_BATCH_DRAIN_LIMIT) {  // 在途界护（此时 preSqCnt==0）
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
    int32_t ret = queued > 0 ? asccomm.drain(bh) : asc::HCOMM_SUCCESS;
    DsaRmtStatusSet(w, 1, queued);  // word1：本核搬运行数
    DsaRmtStatusFinish(w, ret == asc::HCOMM_SUCCESS ? 0 : 0x500 + (static_cast<uint64_t>(ret) & 0xFFFFFF));
    DsaRmtKernelEpilogue();
}
