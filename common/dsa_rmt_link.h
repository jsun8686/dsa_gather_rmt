/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 建链配方与启动握手协议（client ext 与 server 共用，单对拓扑）。
 *
 * 配方（两侧对称公式生成，无需带外交换端口/名字）：
 *   - 两侧各建 nCores×nChPerCore 个同 EID 独立 endpoint（平铺 idx = g*nCh+n；
 *     Jetty/SQ 随 endpoint 隔离——每 endpoint 只能兑现一条通道，实测同 endpoint
 *     多通道建链网络层崩溃）；
 *   - 每 (g,n) 建一条通道：server.ep(idx) ↔ client.ep(idx)，port =
 *     portBase + g*nChPerCore + n，role 固定（server=SERVER 监听 / client=CLIENT 连接）；
 *   - 通道名 = tag（nCores==1 且 nChPerCore==1）或 tag_c<g>（仅多核）或
 *     tag_c<g>_<n>（多段；规避通信库同名通道 ret=9）；
 *   - 内存注册对称：两侧各在 ep[g] 上注册 1 块内存（exchangeAllMems 握手要求
 *     locNum == rmtNum，非对称注册计数会报 BUFFER count mismatch → 建链失败）；
 *   - 逐核 MemImport：client 导入 server 段 desc、server 导入 client 池 desc，各核各一份。
 *
 * 握手（一次性 TCP，会话存续期间保持连接，EOF 即会话结束）：
 *   client → server：DsaRmtHello（client desc + client memDesc + nChPerCore）
 *   server → client：DsaRmtWelcome（seg 基址/尺寸 + server desc + server memDesc
 *                    + portBase + tag + nCores + nChPerCore 回显）
 */

#ifndef DSA_RMT_LINK_H
#define DSA_RMT_LINK_H

#include <cstdint>

constexpr uint32_t DSA_RMT_MAX_CORES = 48;      // 逐核通道数上限（hcomm 单进程通道配额内）
constexpr uint32_t DSA_RMT_MAX_CH_PER_CORE = 8; // 每核通道数上限（多段路由；上层控制）
constexpr uint32_t DSA_RMT_MAGIC = 0x44534D52u; // "DSMR"
constexpr uint32_t DSA_RMT_VERSION = 2u;        // v2：Hello/Welcome 增加 nChPerCore
constexpr uint32_t DSA_RMT_EP_DESC_BUF = 160;   // ≥ sizeof(EndpointDesc)（server 侧静态断言锚定）
constexpr uint32_t DSA_RMT_MEM_DESC_MAX = 1024;
constexpr uint32_t DSA_RMT_TAG_MAX = 64;

// 通道端口：portBase + 核号×每核通道数 + 通道号（端口与通道名的生成公式两侧对称，
// 无需带外协商；nChPerCore=1 时退化为 v1 的 base+g）
constexpr uint16_t DsaRmtChannelPort(uint16_t portBase, uint32_t g, uint32_t n, uint32_t nCh)
{
    return static_cast<uint16_t>(portBase + g * nCh + n);
}

// 握手帧（pragma pack(1)，两侧编解码一致）
#pragma pack(push, 1)
struct DsaRmtHello {   // client → server
    uint32_t magic;
    uint32_t version;
    uint32_t nCores;                                  // ≤ DSA_RMT_MAX_CORES
    uint32_t nChPerCore;                              // 每核通道数（1..DSA_RMT_MAX_CH_PER_CORE）
    uint32_t memDescLen;
    uint8_t epDesc[DSA_RMT_EP_DESC_BUF];              // client per-core desc（内容同源）
    uint8_t memDesc[DSA_RMT_MEM_DESC_MAX];            // client 本地池注册 desc
};
struct DsaRmtWelcome {  // server → client
    uint32_t magic;
    uint32_t version;
    uint32_t nCores;                                  // 回显（与 Hello 校验一致）
    uint32_t nChPerCore;                              // 回显（与 Hello 校验一致）
    uint32_t portBase;
    uint64_t segBase;                                 // 远端段基址（device VA）
    uint64_t segSize;
    uint32_t memDescLen;
    uint32_t tagLen;
    uint8_t memDesc[DSA_RMT_MEM_DESC_MAX];            // server 段注册 desc
    uint8_t epDesc[DSA_RMT_EP_DESC_BUF];              // server per-core desc（内容同源）
    char tag[DSA_RMT_TAG_MAX];                        // 通道名前缀
};
#pragma pack(pop)

#endif  // DSA_RMT_LINK_H
