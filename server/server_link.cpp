/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * server 侧建链服务实现（dlsym libhcomm + libascendcl，无 CANN 头依赖）。
 */

#include "server_link.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <thread>

#include "common/eid_resolver.h"

namespace dsa_rmt {

namespace {

// 握手帧内 desc 缓冲与 EndpointDesc ABI 的锚定：hcomm 头升级导致 sizeof 变化时
// 此处编译失败（而非线上握手截断）
static_assert(sizeof(EndpointDesc) <= DSA_RMT_EP_DESC_BUF, "DSA_RMT_EP_DESC_BUF too small for EndpointDesc ABI");

const char *TsNow()
{
    static thread_local char buf[32];
    timespec ts{};
    clock_gettime(CLOCK_REALTIME, &ts);
    tm tmv{};
    localtime_r(&ts.tv_sec, &tmv);
    (void)snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03d", tmv.tm_hour, tmv.tm_min, tmv.tm_sec,
                   static_cast<int>(ts.tv_nsec / 1000000));
    return buf;
}

// 通道名：与 client 侧同公式（单通道 tag / 多核 tag_c<g> / 多段 tag_c<g>_<n>）
std::string ChannelName(const std::string &tag, uint32_t nCores, uint32_t nCh, uint32_t g, uint32_t n)
{
    if (nCores == 1 && nCh == 1) {
        return tag;
    }
    if (nCh == 1) {
        return tag + "_c" + std::to_string(g);
    }
    return tag + "_c" + std::to_string(g) + "_" + std::to_string(n);
}

bool RecvAll(int fd, void *buf, size_t len)
{
    uint8_t *p = static_cast<uint8_t *>(buf);
    size_t got = 0;
    while (got < len) {
        const ssize_t r = recv(fd, p + got, len - got, 0);
        if (r <= 0) {
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

bool SendAll(int fd, const void *buf, size_t len)
{
    const uint8_t *p = static_cast<const uint8_t *>(buf);
    size_t sent = 0;
    while (sent < len) {
        const ssize_t r = send(fd, p + sent, len - sent, 0);
        if (r <= 0) {
            return false;
        }
        sent += static_cast<size_t>(r);
    }
    return true;
}

}  // namespace

int RmtServerLink::Init(const std::string &hcommLib, const std::string &aclLib, int32_t deviceId,
                        const std::string &rootinfoPath, uint16_t portBase, const std::string &tag)
{
    portBase_ = portBase;
    tag_ = tag;
    deviceId_ = deviceId;

    aclLib_ = dlopen(aclLib.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (aclLib_ == nullptr) {
        printf("[server][ERROR] dlopen %s failed: %s\n", aclLib.c_str(), dlerror());
        return -1;
    }
    hcommLib_ = dlopen(hcommLib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (hcommLib_ == nullptr) {
        printf("[server][ERROR] dlopen %s failed: %s\n", hcommLib.c_str(), dlerror());
        return -1;
    }

#define SERVER_DLSYM(dst, handle, name)                                                                 \
    do {                                                                                                \
        (dst) = reinterpret_cast<decltype(dst)>(dlsym((handle), (name)));                                \
        if ((dst) == nullptr) {                                                                          \
            printf("[server][ERROR] dlsym %s failed: %s\n", (name), dlerror());                          \
            return -1;                                                                                   \
        }                                                                                                \
    } while (0)

    SERVER_DLSYM(fnSetDevice, aclLib_, "aclrtSetDevice");
    SERVER_DLSYM(fnMalloc, aclLib_, "aclrtMalloc");
    SERVER_DLSYM(fnFree, aclLib_, "aclrtFree");
    SERVER_DLSYM(fnEndpointCreate, hcommLib_, "HcommEndpointCreate");
    SERVER_DLSYM(fnEndpointDestroy, hcommLib_, "HcommEndpointDestroy");
    SERVER_DLSYM(fnMemReg, hcommLib_, "HcommMemReg");
    SERVER_DLSYM(fnMemUnreg, hcommLib_, "HcommMemUnreg");
    SERVER_DLSYM(fnMemExport, hcommLib_, "HcommMemExport");
    SERVER_DLSYM(fnMemImport, hcommLib_, "HcommMemImport");
    SERVER_DLSYM(fnMemUnimport, hcommLib_, "HcommMemUnimport");
    SERVER_DLSYM(fnChannelCreate, hcommLib_, "HcommChannelCreate");
    SERVER_DLSYM(fnChannelGetStatus, hcommLib_, "HcommChannelGetStatus");
    SERVER_DLSYM(fnChannelDestroy, hcommLib_, "HcommChannelDestroy");
#undef SERVER_DLSYM

    if (fnSetDevice(deviceId) != 0) {
        printf("[server][ERROR] aclrtSetDevice failed, deviceId=%d\n", deviceId);
        return -1;
    }

    int32_t (*getPhyId)(int32_t, int32_t *) =
        reinterpret_cast<int32_t (*)(int32_t, int32_t *)>(dlsym(aclLib_, "aclrtGetPhyDevIdByLogicDevId"));
    if (getPhyId == nullptr) {
        printf("[server][ERROR] dlsym aclrtGetPhyDevIdByLogicDevId failed: %s\n", dlerror());
        return -1;
    }
    int32_t phyId = -1;
    if (getPhyId(deviceId, &phyId) != 0 || phyId < 0) {
        printf("[server][ERROR] aclrtGetPhyDevIdByLogicDevId failed, deviceId=%d\n", deviceId);
        return -1;
    }
    std::array<uint8_t, DSA_RMT_EID_LEN> eid{};
    if (DsaRmtResolveEid(rootinfoPath, static_cast<uint32_t>(phyId), eid) != 0) {
        printf("[server][ERROR] EID resolve failed, phyId=%d rootinfo=%s\n", phyId, rootinfoPath.c_str());
        return -1;
    }
    printf("[server] EID resolved, deviceId=%d phyId=%d eid=%s\n", deviceId, phyId,
           DsaRmtEidToString(eid).c_str());

    // desc 构建（DEVICE + EID + 拓扑四元组；缺拓扑字段时握手无法推进，容忍降级为 0）
    if (EndpointDescInit(&localDesc_, 1) != 0) {
        printf("[server][ERROR] EndpointDescInit failed\n");
        return -1;
    }
    localDesc_.protocol = COMM_PROTOCOL_UBC_CTP;
    localDesc_.commAddr.type = COMM_ADDR_TYPE_EID;
    memcpy(localDesc_.commAddr.eid, eid.data(), DSA_RMT_EID_LEN);
    localDesc_.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    localDesc_.loc.device.devPhyId = static_cast<uint32_t>(phyId);
    auto rtGetDeviceInfo = reinterpret_cast<int32_t (*)(uint32_t, int32_t, int32_t, int64_t *)>(
        dlsym(aclLib_, "rtGetDeviceInfo"));
    if (rtGetDeviceInfo != nullptr) {
        constexpr int32_t kInfoSdid = 26;
        constexpr int32_t kInfoServerId = 27;
        constexpr int32_t kInfoSuperPodId = 28;
        int64_t v = 0;
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSdid, &v) == 0) {
            localDesc_.loc.device.superDevId = static_cast<uint32_t>(v);
        }
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoServerId, &v) == 0) {
            localDesc_.loc.device.serverIdx = static_cast<uint32_t>(v);
        }
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSuperPodId, &v) == 0) {
            localDesc_.loc.device.superPodIdx = static_cast<uint32_t>(v);
        }
        printf("[server] topology: phyId=%d sdid=%u serverIdx=%u superPodIdx=%u\n", phyId,
               localDesc_.loc.device.superDevId, localDesc_.loc.device.serverIdx,
               localDesc_.loc.device.superPodIdx);
    }
    return 0;
}

int RmtServerLink::AllocSeg(uint64_t sizeBytes)
{
    if (sizeBytes == 0) {
        printf("[server][ERROR] seg size must be positive\n");
        return -1;
    }
    const uint64_t align = 2ULL * 1024 * 1024;
    const uint64_t aligned = (sizeBytes + align - 1) / align * align;
    if (fnMalloc(&segPtr_, static_cast<size_t>(aligned), 0) != 0 || segPtr_ == nullptr) {
        printf("[server][ERROR] aclrtMalloc failed, size=%llu aligned=%llu\n",
               static_cast<unsigned long long>(sizeBytes), static_cast<unsigned long long>(aligned));
        return -1;
    }
    segBase_ = reinterpret_cast<uint64_t>(segPtr_);
    segSize_ = aligned;
    printf("[server] seg alloc ok, base=0x%llx size=%llu mem=hbm\n", static_cast<unsigned long long>(segBase_),
           static_cast<unsigned long long>(segSize_));
    return 0;
}

int RmtServerLink::BuildSessionEndpoints(ServerSession &s, const DsaRmtHello &hello)
{
    // Plan B：每 (g,n) 一 endpoint（平铺 idx = g*nCh+n；与 client init 期拓扑对称）
    const uint32_t epTotal = s.nCores * s.nCh;
    for (uint32_t i = 0; i < epTotal; ++i) {
        HcommResult ret = fnEndpointCreate(&localDesc_, &s.endpoints[i]);
        if (ret != 0 || s.endpoints[i] == nullptr) {
            printf("[server][ERROR] EndpointCreate(ep %u) ret=%d\n", i, ret);
            return -1;
        }
    }
    // 段在各 ep 上各注册一次（与 client 逐 endpoint 注册对称——握手计数相等契约）
    char memTag[64];
    (void)snprintf(memTag, sizeof(memTag), "%s_seg", tag_.c_str());
    CommMem mem{};
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void *>(segBase_);
    mem.size = segSize_;
    for (uint32_t i = 0; i < epTotal; ++i) {
        HcommResult ret = fnMemReg(s.endpoints[i], memTag, &mem, &s.memHandles[i]);
        if (ret != 0 || s.memHandles[i] == nullptr) {
            printf("[server][ERROR] MemReg(ep %u) ret=%d\n", i, ret);
            return -1;
        }
        void *desc = nullptr;
        uint32_t descLen = 0;
        ret = fnMemExport(s.endpoints[i], s.memHandles[i], &desc, &descLen);
        if (ret != 0 || desc == nullptr || descLen == 0 || descLen > DSA_RMT_MEM_DESC_MAX) {
            printf("[server][ERROR] MemExport(ep %u) ret=%d descLen=%u\n", i, ret, descLen);
            return -1;
        }
        if (i == 0) {
            memDesc_.assign(static_cast<uint8_t *>(desc), static_cast<uint8_t *>(desc) + descLen);
            memDescLen_ = descLen;
        } else if (descLen != memDescLen_) {
            printf("[server][ERROR] mem desc len differs across endpoints: i0=%u i%u=%u\n", memDescLen_, i, descLen);
            return -1;
        }
    }
    // 逐核导入 client 池 desc（对称导入；同一 desc 每会话只导一次组）
    if (hello.memDescLen == 0 || hello.memDescLen > DSA_RMT_MEM_DESC_MAX) {
        printf("[server][ERROR] hello memDescLen invalid: %u\n", hello.memDescLen);
        return -1;
    }
    for (uint32_t i = 0; i < epTotal; ++i) {
        CommMem remote{};
        HcommResult ret = fnMemImport(s.endpoints[i], hello.memDesc, hello.memDescLen, &remote);
        if (ret != 0) {
            printf("[server][ERROR] MemImport(ep %u) ret=%d\n", i, ret);
            return -1;
        }
    }
    s.remoteImported = true;
    s.peerMemDesc.assign(hello.memDesc, hello.memDesc + hello.memDescLen);
    printf("[server] session endpoints ok, cores=%u ch/core=%u (per-endpoint reg+import symmetric)\n", s.nCores,
           s.nCh);
    return 0;
}

int RmtServerLink::BuildSessionChannels(ServerSession &s, const DsaRmtHello &hello)
{
    const EndpointDesc *peerDesc = reinterpret_cast<const EndpointDesc *>(hello.epDesc);
    const uint32_t nCh = s.nCh;
    for (uint32_t g = 0; g < s.nCores; ++g) {
        for (uint32_t n = 0; n < nCh; ++n) {
            // Plan B：每 (g,n) 一 endpoint 一通道（count=1——Jetty 随 endpoint 隔离，
            // 同 endpoint 多通道建链实测崩溃）
            HcommChannelDesc desc{};
            if (HcommChannelDescInit(&desc, 1) != 0) {
                printf("[server][ERROR] HcommChannelDescInit failed\n");
                return -1;
            }
            desc.remoteEndpoint = *peerDesc;
            desc.notifyNum = 1;
            desc.exchangeAllMems = true;  // 每侧单内存，建链时全量交换
            desc.role = HCOMM_SOCKET_ROLE_SERVER;
            desc.port = DsaRmtChannelPort(portBase_, g, n, nCh);  // 两侧对称公式
            desc.qos = 0;
            const std::string name = ChannelName(tag_, s.nCores, nCh, g, n);  // 两侧对称命名
            desc.channelName = const_cast<char *>(name.c_str());

            const uint32_t idx = g * nCh + n;
            HcommResult ret = 0;
            for (int attempt = 0; attempt < 3; ++attempt) {  // 端口残留退避重试
                s.channels[idx] = 0;
                ret = fnChannelCreate(s.endpoints[idx], COMM_ENGINE_AIV, &desc, 1, &s.channels[idx]);
                printf("[server] %s ChannelCreate(ep=%u port=%u name=%s) ret=%d attempt=%d\n", TsNow(), idx,
                       desc.port, name.c_str(), ret, attempt);
                if (ret == 0) {
                    break;
                }
                if (attempt < 2) {
                    std::this_thread::sleep_for(std::chrono::seconds(1));
                }
            }
            if (ret != 0) {
                printf("[server][ERROR] ChannelCreate(ep=%u) failed, ret=%d\n", idx, ret);
                return -1;
            }
        }
    }
    return 0;
}

void RmtServerLink::DestroySession(ServerSession &s)
{
    s.released = true;  // 驱动线程退出
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (uint32_t g = 0; g < s.nCores; ++g) {
        for (uint32_t n = 0; n < s.nCh; ++n) {
            const uint32_t idx = g * s.nCh + n;
            if (s.channels[idx] != 0) {
                printf("[server] %s ChannelDestroy(g=%u n=%u) begin\n", TsNow(), g, n);
                (void)fnChannelDestroy(&s.channels[idx], 1);
                printf("[server] %s ChannelDestroy(g=%u n=%u) done\n", TsNow(), g, n);
                s.channels[idx] = 0;
            }
        }
    }
    if (s.remoteImported) {
        (void)fnMemUnimport(s.endpoints[0], s.peerMemDesc.data(), static_cast<uint32_t>(s.peerMemDesc.size()));
        s.remoteImported = false;
    }
    const uint32_t epTotal = s.nCores * s.nCh;
    for (uint32_t i = 0; i < epTotal; ++i) {
        if (s.memHandles[i] != nullptr && s.endpoints[i] != nullptr) {
            (void)fnMemUnreg(s.endpoints[i], s.memHandles[i]);
            s.memHandles[i] = nullptr;
        }
    }
    for (uint32_t i = 0; i < epTotal; ++i) {
        if (s.endpoints[i] != nullptr) {
            (void)fnEndpointDestroy(s.endpoints[i]);
            s.endpoints[i] = nullptr;
        }
    }
    s.nCores = 0;
}

int RmtServerLink::SendWelcome(int connFd, const ServerSession &s) const
{
    DsaRmtWelcome welcome{};
    welcome.magic = DSA_RMT_MAGIC;
    welcome.version = DSA_RMT_VERSION;
    welcome.nCores = s.nCores;
    welcome.nChPerCore = s.nCh;
    welcome.portBase = portBase_;
    welcome.segBase = segBase_;
    welcome.segSize = segSize_;
    welcome.memDescLen = memDescLen_;
    welcome.tagLen = static_cast<uint32_t>(tag_.size());
    memcpy(welcome.memDesc, memDesc_.data(), memDescLen_);
    memcpy(welcome.epDesc, &localDesc_, sizeof(localDesc_));
    memcpy(welcome.tag, tag_.c_str(), tag_.size());
    if (!SendAll(connFd, &welcome, sizeof(welcome))) {
        printf("[server][ERROR] send welcome failed\n");
        return -1;
    }
    return 0;
}

int RmtServerLink::ServeSession(int connFd)
{
    DsaRmtHello hello{};
    if (!RecvAll(connFd, &hello, sizeof(hello))) {
        printf("[server][ERROR] recv hello failed\n");
        return -1;
    }
    if (hello.magic != DSA_RMT_MAGIC || hello.version != DSA_RMT_VERSION ||
        hello.nCores == 0 || hello.nCores > SERVER_MAX_CORES ||
        hello.nChPerCore == 0 || hello.nChPerCore > DSA_RMT_MAX_CH_PER_CORE) {
        printf("[server][ERROR] invalid hello: magic=0x%x version=%u nCores=%u nChPerCore=%u\n", hello.magic,
               hello.version, hello.nCores, hello.nChPerCore);
        return -1;
    }
    if (hello.memDescLen == 0 || hello.memDescLen > DSA_RMT_MEM_DESC_MAX) {
        printf("[server][ERROR] hello memDescLen invalid: %u\n", hello.memDescLen);
        return -1;
    }

    auto session = std::make_shared<ServerSession>();
    session->nCores = hello.nCores;
    session->nCh = hello.nChPerCore;
    printf("[server] %s session begin, cores=%u ch/core=%u\n", TsNow(), hello.nCores, hello.nChPerCore);
    if (BuildSessionEndpoints(*session, hello) != 0) {
        DestroySession(*session);
        return -1;
    }
    if (SendWelcome(connFd, *session) != 0) {
        DestroySession(*session);
        return -1;
    }
    if (BuildSessionChannels(*session, hello) != 0) {
        DestroySession(*session);
        return -1;
    }

    // 建链状态驱动线程（GetStatus 是状态机推进器；单线程轮询全部通道直至 READY/终态）
    {
        const auto sref = session;
        std::thread([this, sref] {
            if (fnSetDevice != nullptr) {
                (void)fnSetDevice(deviceId_);  // 线程私有 device 上下文
            }
            std::array<int32_t, SERVER_MAX_ENDPOINTS> statuses{};
            std::array<int32_t, SERVER_MAX_ENDPOINTS> lastStatuses{};
            lastStatuses.fill(-99);
            for (int i = 0; i < 120 && !sref->released; ++i) {  // 120s 窗口 @1s
                const uint32_t n = sref->nCores * sref->nCh;
                const int r = fnChannelGetStatus(sref->channels, n, statuses.data());
                bool anyFlip = false;
                bool allReady = true;
                bool anyTerminal = false;
                for (uint32_t c = 0; c < n; ++c) {
                    if (statuses[c] != lastStatuses[c]) {
                        anyFlip = true;
                        lastStatuses[c] = statuses[c];
                    }
                    if (statuses[c] != 0) {
                        allReady = false;
                    }
                    if (statuses[c] >= HCOMM_CHANNEL_STATUS_FAILED_INTERNAL) {
                        anyTerminal = true;
                    }
                }
                if (anyFlip || i % 10 == 0) {
                    printf("[server] %s chStatus r=%d (0=READY 1=IN_PROGRESS >=2=FAIL):", TsNow(), r);
                    for (uint32_t c = 0; c < n; ++c) {
                        printf(" [%u]=%d", c, statuses[c]);
                    }
                    printf("%s\n", anyFlip ? " FLIP" : "");
                }
                if (allReady || anyTerminal || r != 0) {
                    break;
                }
                fflush(stdout);
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }).detach();
    }

    // 会话保活：阻塞读握手连接，EOF 即客户端结束（正常关闭或进程退出）
    uint8_t byte = 0;
    while (recv(connFd, &byte, 1, 0) > 0) {
    }
    printf("[server] %s session eof, destroying\n", TsNow());
    DestroySession(*session);
    return 0;
}

void RmtServerLink::Close()
{
    if (segPtr_ != nullptr) {
        (void)fnFree(segPtr_);
        segPtr_ = nullptr;
        segBase_ = 0;
        segSize_ = 0;
    }
    memDesc_.clear();
    memDescLen_ = 0;
}

}  // namespace dsa_rmt
