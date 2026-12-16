/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 远端内存 peer 的建链服务（server 侧，单对拓扑）：
 *   - 常驻一段注册内存（HBM：aclrtMalloc；host DRAM：mmap + halHostRegister
 *     映射为设备地址（DVA）后注册，可选绑定到指定 NUMA 节点；均 2MB 对齐）；
 *   - 每个客户端会话按 Hello.nCores 建 per-core endpoint（同 EID），把段在各
 *     ep[g] 上各注册一次（与 client 的逐核注册对称——exchangeAllMems 握手
 *     要求两侧注册计数相等），并逐核导入 client 池 desc；
 *   - 逐核建 SERVER 角色通道（port = portBase + g，名 = tag[_c<g>]，与 client
 *     侧对称公式一致）；单线程驱动 GetStatus 轮询（建链状态机推进器）；
 *   - 会话由握手 TCP 连接的生命周期承载：EOF 即会话结束，逆序销毁后接受下一个。
 */

#ifndef DSA_RMT_SERVER_LINK_H
#define DSA_RMT_SERVER_LINK_H

#include <array>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "common/dsa_rmt_link.h"
#include "common/hcomm/hcomm_res.h"

namespace dsa_rmt {

constexpr uint32_t SERVER_MAX_CORES = DSA_RMT_MAX_CORES;

enum class SegKind { SEG_HBM, SEG_HOST };

// 单个客户端会话（一个握手连接的生命周期）
struct ServerSession {
    uint32_t nCores = 0;
    EndpointHandle endpoints[SERVER_MAX_CORES]{};   // ep[g]（会话级）
    HcommMemHandle memHandles[SERVER_MAX_CORES]{};  // 段在各 ep[g] 上的注册句柄
    ChannelHandle channels[SERVER_MAX_CORES]{};     // 通道 g（SERVER 角色，port=base+g）
    bool remoteImported = false;                    // client 池 desc 已逐核导入
    std::vector<uint8_t> peerMemDesc;               // Unimport 用副本
    std::atomic<bool> released{false};              // 驱动线程退出标志
};

class RmtServerLink {
public:
    // dlopen acl/hcomm + SetDevice + EID 解析（eidLayer 选层，语义见 eid_resolver.h）
    // + desc 构建（不含段分配）
    int Init(const std::string &hcommLib, const std::string &aclLib, int32_t deviceId,
             const std::string &rootinfoPath, uint16_t portBase, const std::string &tag,
             uint32_t eidLayer = 0);

    // 段分配（2MB 对齐向上取整；HBM 走 aclrtMalloc，host 走 mmap 并经
    // halHostRegister 映射取 DVA 作注册地址；numaNode>=0 时 host 段以
    // MPOL_BIND 绑定到该 NUMA 节点，hbm 段不接受绑定；须在 Init 之后调用）
    int AllocSeg(uint64_t sizeBytes, SegKind kind, int32_t numaNode);

    uint64_t SegBase() const { return segBase_; }
    uint64_t SegSize() const { return segSize_; }
    uint16_t PortBase() const { return portBase_; }
    const std::string &Tag() const { return tag_; }

    // 服务一个会话：读 Hello → 建链（endpoint×N / 注册×N / 导入×N / 通道×N）→
    // 应答 Welcome → 启动状态驱动线程 → 阻塞等待连接 EOF → 逆序销毁会话。
    // 返回 0 表示会话正常结束（客户端主动断开），非 0 为协议/建链错误。
    int ServeSession(int connFd);

    // 段释放 + 端点/库清理（退出路径；会话已由 ServeSession 自行清理）
    void Close();

private:
    int BuildSessionEndpoints(ServerSession &s, const DsaRmtHello &hello);
    int BuildSessionChannels(ServerSession &s, const DsaRmtHello &hello);
    void DestroySession(ServerSession &s);
    int SendWelcome(int connFd, const ServerSession &s) const;
    const EndpointDesc &LocalDesc() const { return localDesc_; }
    uint32_t MemDescLen() const { return memDescLen_; }
    const uint8_t *MemDesc() const { return memDesc_.data(); }

    // hcomm dlsym 表
    HcommResult (*fnEndpointCreate)(const EndpointDesc *, EndpointHandle *) = nullptr;
    HcommResult (*fnEndpointDestroy)(EndpointHandle) = nullptr;
    HcommResult (*fnMemReg)(EndpointHandle, const char *, const CommMem *, HcommMemHandle *) = nullptr;
    HcommResult (*fnMemUnreg)(EndpointHandle, HcommMemHandle) = nullptr;
    HcommResult (*fnMemExport)(EndpointHandle, HcommMemHandle, void **, uint32_t *) = nullptr;
    HcommResult (*fnMemImport)(EndpointHandle, const void *, uint32_t, CommMem *) = nullptr;
    HcommResult (*fnMemUnimport)(EndpointHandle, const void *, uint32_t) = nullptr;
    HcommResult (*fnChannelCreate)(EndpointHandle, CommEngine, HcommChannelDesc *, uint32_t,
                                   ChannelHandle *) = nullptr;
    HcommResult (*fnChannelGetStatus)(const ChannelHandle *, uint32_t, int32_t *) = nullptr;
    HcommResult (*fnChannelDestroy)(const ChannelHandle *, uint32_t) = nullptr;

    int32_t (*fnSetDevice)(int32_t) = nullptr;  // 驱动线程重绑 device 上下文用

    int32_t (*fnHalHostRegister)(void *, uint64_t, uint32_t, uint32_t, void **) = nullptr;
    int32_t (*fnHalHostUnregisterEx)(void *, uint32_t, uint32_t) = nullptr;
    void *halLib_ = nullptr;  // libascend_hal.so（host 段注册惰性加载）

    void *hcommLib_ = nullptr;
    void *aclLib_ = nullptr;
    int32_t deviceId_ = -1;
    SegKind segKind_ = SegKind::SEG_HBM;
    EndpointDesc localDesc_{};
    uint64_t segBase_ = 0;
    uint64_t segSize_ = 0;
    void *segPtr_ = nullptr;
    int32_t (*fnMalloc)(void **, size_t, int32_t) = nullptr;
    int32_t (*fnFree)(void *) = nullptr;
    std::vector<uint8_t> memDesc_;  // 段注册 desc（ep[0] 的导出，跨 g 一致）
    uint32_t memDescLen_ = 0;
    uint16_t portBase_ = 0;
    std::string tag_;
};

}  // namespace dsa_rmt

#endif  // DSA_RMT_SERVER_LINK_H
