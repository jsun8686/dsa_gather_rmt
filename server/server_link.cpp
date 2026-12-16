/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * server 侧建链服务实现（dlsym libhcomm + libascendcl，无 CANN 头依赖）。
 */

#include "server_link.h"

#include <arpa/inet.h>
#include <dlfcn.h>
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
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

constexpr uint32_t HOST_MEM_MAP_DEV = 3;  // libascend_hal halHostRegister 的映射 flag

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

// 通道名：tag（单核）或 tag_c<g>（多核——规避通信库同名通道创建失败）
std::string ChannelName(const std::string &tag, uint32_t nCores, uint32_t g)
{
    if (nCores == 1) {
        return tag;
    }
    return tag + "_c" + std::to_string(g);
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
                        const std::string &rootinfoPath, uint16_t portBase, const std::string &tag,
                        uint32_t eidLayer)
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
    if (DsaRmtResolveEid(rootinfoPath, static_cast<uint32_t>(phyId), eid, eidLayer) != 0) {
        printf("[server][ERROR] EID resolve failed, phyId=%d rootinfo=%s\n", phyId, rootinfoPath.c_str());
        return -1;
    }
    printf("[server] EID resolved, deviceId=%d phyId=%d eid=%s (layer=%u)\n", deviceId, phyId,
           DsaRmtEidToString(eid).c_str(), eidLayer);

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

// 解析 /proc/self/numa_maps 中包含 addr 的 VMA，抽取各 NUMA 节点落页数（非致命诊断）：
// 行按地址升序，取起始地址不大于 addr 的最后一行；令牌形如 N<idx>=<pages>。
static void ReadSegNumaStats(uint64_t addr, char *out, size_t outLen)
{
    out[0] = '\0';
    FILE *fp = fopen("/proc/self/numa_maps", "r");
    if (fp == nullptr) {
        return;
    }
    char line[1024];
    char vma[1024] = "";
    uint64_t vmaStart = 0;
    bool found = false;
    while (fgets(line, sizeof(line), fp) != nullptr) {
        const uint64_t start = strtoull(line, nullptr, 16);
        if (start > addr) {
            break;
        }
        if (!found || start >= vmaStart) {
            found = true;
            vmaStart = start;
            (void)snprintf(vma, sizeof(vma), "%s", line);
        }
    }
    (void)fclose(fp);
    if (!found) {
        return;
    }
    size_t pos = 0;
    for (char *tok = strtok(vma, " \t\n"); tok != nullptr; tok = strtok(nullptr, " \t\n")) {
        if (tok[0] == 'N' && strchr(tok, '=') != nullptr) {
            const int n = snprintf(out + pos, outLen - pos, "%s%s", pos == 0 ? "" : " ", tok);
            if (n <= 0 || static_cast<size_t>(n) >= outLen - pos) {
                break;
            }
            pos += static_cast<size_t>(n);
        }
    }
}

int RmtServerLink::AllocSeg(uint64_t sizeBytes, SegKind kind, int32_t numaNode)
{
    if (sizeBytes == 0) {
        printf("[server][ERROR] seg size must be positive\n");
        return -1;
    }
    const uint64_t align = 2ULL * 1024 * 1024;
    const uint64_t aligned = (sizeBytes + align - 1) / align * align;
    segKind_ = kind;
    const char *kindName = "hbm";
    if (kind == SegKind::SEG_HBM) {
        if (numaNode >= 0) {
            printf("[server][ERROR] numa binding only applies to host segments\n");
            return -1;
        }
        if (fnMalloc(&segPtr_, static_cast<size_t>(aligned), 0) != 0 || segPtr_ == nullptr) {
            printf("[server][ERROR] aclrtMalloc failed, size=%llu aligned=%llu\n",
                   static_cast<unsigned long long>(sizeBytes), static_cast<unsigned long long>(aligned));
            return -1;
        }
        segBase_ = reinterpret_cast<uint64_t>(segPtr_);
    } else {
        kindName = "host";
        void *base = mmap(nullptr, static_cast<size_t>(aligned), PROT_READ | PROT_WRITE,
                          MAP_ANONYMOUS | MAP_PRIVATE | MAP_HUGETLB, -1, 0);
        if (base == MAP_FAILED) {
            base = mmap(nullptr, static_cast<size_t>(aligned), PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE,
                        -1, 0);
        }
        if (base == MAP_FAILED) {
            printf("[server][ERROR] mmap failed, aligned=%llu\n", static_cast<unsigned long long>(aligned));
            return -1;
        }
        segPtr_ = base;
        segBase_ = reinterpret_cast<uint64_t>(base);
        if (numaNode >= 0) {
            unsigned long nodemask = 1UL << static_cast<unsigned long>(numaNode);
            if (syscall(SYS_mbind, base, static_cast<size_t>(aligned), MPOL_BIND, &nodemask,
                        sizeof(unsigned long) * 8, 0UL) != 0) {
                printf("[server][ERROR] mbind to numa node %d failed, errno=%d\n", numaNode, errno);
                (void)munmap(segPtr_, static_cast<size_t>(aligned));
                segPtr_ = nullptr;
                segBase_ = 0;
                return -1;
            }
        }
        if (halLib_ == nullptr) {
            halLib_ = dlopen("libascend_hal.so", RTLD_NOW | RTLD_NODELETE);
            if (halLib_ == nullptr) {
                printf("[server][ERROR] dlopen libascend_hal.so failed: %s\n", dlerror());
                (void)munmap(segPtr_, static_cast<size_t>(aligned));
                segPtr_ = nullptr;
                segBase_ = 0;
                return -1;
            }
            fnHalHostRegister = reinterpret_cast<decltype(fnHalHostRegister)>(
                dlsym(halLib_, "halHostRegister"));
            fnHalHostUnregisterEx = reinterpret_cast<decltype(fnHalHostUnregisterEx)>(
                dlsym(halLib_, "halHostUnregisterEx"));
            if (fnHalHostRegister == nullptr || fnHalHostUnregisterEx == nullptr) {
                printf("[server][ERROR] dlsym halHostRegister/halHostUnregisterEx failed\n");
                (void)munmap(segPtr_, static_cast<size_t>(aligned));
                segPtr_ = nullptr;
                segBase_ = 0;
                return -1;
            }
        }
        void *dva = nullptr;
        if (fnHalHostRegister(segPtr_, aligned, HOST_MEM_MAP_DEV, static_cast<uint32_t>(deviceId_), &dva) != 0 ||
            dva == nullptr) {
            printf("[server][ERROR] halHostRegister failed, aligned=%llu\n",
                   static_cast<unsigned long long>(aligned));
            (void)munmap(segPtr_, static_cast<size_t>(aligned));
            segPtr_ = nullptr;
            segBase_ = 0;
            return -1;
        }
        segBase_ = reinterpret_cast<uint64_t>(dva);
    }
    segSize_ = aligned;
    char numaSuffix[192] = "";
    if (numaNode >= 0) {
        char stats[128] = "";
        ReadSegNumaStats(reinterpret_cast<uint64_t>(segPtr_), stats, sizeof(stats));
        (void)snprintf(numaSuffix, sizeof(numaSuffix), " numa-node=%d (%s)",
                       numaNode, stats[0] != '\0' ? stats : "numa stats unavailable");
    }
    printf("[server] seg alloc ok, base=0x%llx size=%llu mem=%s%s\n", static_cast<unsigned long long>(segBase_),
           static_cast<unsigned long long>(segSize_), kindName, numaSuffix);
    return 0;
}

int RmtServerLink::BuildSessionEndpoints(ServerSession &s, const DsaRmtHello &hello)
{
    for (uint32_t g = 0; g < s.nCores; ++g) {
        HcommResult ret = fnEndpointCreate(&localDesc_, &s.endpoints[g]);
        if (ret != 0 || s.endpoints[g] == nullptr) {
            printf("[server][ERROR] EndpointCreate(core %u) ret=%d\n", g, ret);
            return -1;
        }
    }
    // 段在各 ep[g] 上各注册一次（与 client 逐核注册对称——握手计数相等契约）
    char memTag[64];
    (void)snprintf(memTag, sizeof(memTag), "%s_seg", tag_.c_str());
    CommMem mem{};
    mem.type = (segKind_ == SegKind::SEG_HOST) ? COMM_MEM_TYPE_HOST : COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void *>(segBase_);
    mem.size = segSize_;
    for (uint32_t g = 0; g < s.nCores; ++g) {
        HcommResult ret = fnMemReg(s.endpoints[g], memTag, &mem, &s.memHandles[g]);
        if (ret != 0 || s.memHandles[g] == nullptr) {
            printf("[server][ERROR] MemReg(core %u) ret=%d\n", g, ret);
            return -1;
        }
        void *desc = nullptr;
        uint32_t descLen = 0;
        ret = fnMemExport(s.endpoints[g], s.memHandles[g], &desc, &descLen);
        if (ret != 0 || desc == nullptr || descLen == 0 || descLen > DSA_RMT_MEM_DESC_MAX) {
            printf("[server][ERROR] MemExport(core %u) ret=%d descLen=%u\n", g, ret, descLen);
            return -1;
        }
        if (g == 0) {
            memDesc_.assign(static_cast<uint8_t *>(desc), static_cast<uint8_t *>(desc) + descLen);
            memDescLen_ = descLen;
        } else if (descLen != memDescLen_) {
            printf("[server][ERROR] mem desc len differs across cores: g0=%u g%u=%u\n", memDescLen_, g, descLen);
            return -1;
        }
    }
    // 逐核导入 client 池 desc（对称导入；同一 desc 每会话只导一次组）
    if (hello.memDescLen == 0 || hello.memDescLen > DSA_RMT_MEM_DESC_MAX) {
        printf("[server][ERROR] hello memDescLen invalid: %u\n", hello.memDescLen);
        return -1;
    }
    for (uint32_t g = 0; g < s.nCores; ++g) {
        CommMem remote{};
        HcommResult ret = fnMemImport(s.endpoints[g], hello.memDesc, hello.memDescLen, &remote);
        if (ret != 0) {
            printf("[server][ERROR] MemImport(core %u) ret=%d\n", g, ret);
            return -1;
        }
    }
    s.remoteImported = true;
    s.peerMemDesc.assign(hello.memDesc, hello.memDesc + hello.memDescLen);
    printf("[server] session endpoints ok, cores=%u (per-core reg+import symmetric)\n", s.nCores);
    return 0;
}

int RmtServerLink::BuildSessionChannels(ServerSession &s, const DsaRmtHello &hello)
{
    const EndpointDesc *peerDesc = reinterpret_cast<const EndpointDesc *>(hello.epDesc);
    for (uint32_t g = 0; g < s.nCores; ++g) {
        HcommChannelDesc desc{};
        if (HcommChannelDescInit(&desc, 1) != 0) {
            printf("[server][ERROR] HcommChannelDescInit failed\n");
            return -1;
        }
        desc.remoteEndpoint = *peerDesc;
        desc.notifyNum = 1;
        desc.exchangeAllMems = true;  // 每侧单内存，建链时全量交换
        desc.role = HCOMM_SOCKET_ROLE_SERVER;
        desc.port = DsaRmtChannelPort(portBase_, g);  // 两侧对称公式：base+g
        desc.qos = 0;
        const std::string name = ChannelName(tag_, s.nCores, g);  // 两侧对称命名
        desc.channelName = const_cast<char *>(name.c_str());

        HcommResult ret = 0;
        for (int attempt = 0; attempt < 3; ++attempt) {  // 端口残留退避重试
            s.channels[g] = 0;
            ret = fnChannelCreate(s.endpoints[g], COMM_ENGINE_AIV, &desc, 1, &s.channels[g]);
            printf("[server] %s ChannelCreate(g=%u port=%u name=%s) ret=%d attempt=%d\n", TsNow(), g, desc.port,
                   name.c_str(), ret, attempt);
            if (ret == 0) {
                break;
            }
            if (attempt < 2) {
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        }
        if (ret != 0) {
            printf("[server][ERROR] ChannelCreate(g=%u) failed, ret=%d\n", g, ret);
            return -1;
        }
    }
    return 0;
}

void RmtServerLink::DestroySession(ServerSession &s)
{
    s.released = true;  // 驱动线程退出
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    for (uint32_t g = 0; g < s.nCores; ++g) {
        if (s.channels[g] != 0) {
            printf("[server] %s ChannelDestroy(g=%u) begin\n", TsNow(), g);
            (void)fnChannelDestroy(&s.channels[g], 1);
            printf("[server] %s ChannelDestroy(g=%u) done\n", TsNow(), g);
            s.channels[g] = 0;
        }
    }
    if (s.remoteImported) {
        (void)fnMemUnimport(s.endpoints[0], s.peerMemDesc.data(), static_cast<uint32_t>(s.peerMemDesc.size()));
        s.remoteImported = false;
    }
    for (uint32_t g = 0; g < s.nCores; ++g) {
        if (s.memHandles[g] != nullptr && s.endpoints[g] != nullptr) {
            (void)fnMemUnreg(s.endpoints[g], s.memHandles[g]);
            s.memHandles[g] = nullptr;
        }
    }
    for (uint32_t g = 0; g < s.nCores; ++g) {
        if (s.endpoints[g] != nullptr) {
            (void)fnEndpointDestroy(s.endpoints[g]);
            s.endpoints[g] = nullptr;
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
        hello.nCores == 0 || hello.nCores > SERVER_MAX_CORES) {
        printf("[server][ERROR] invalid hello: magic=0x%x version=%u nCores=%u\n", hello.magic, hello.version,
               hello.nCores);
        return -1;
    }
    if (hello.memDescLen == 0 || hello.memDescLen > DSA_RMT_MEM_DESC_MAX) {
        printf("[server][ERROR] hello memDescLen invalid: %u\n", hello.memDescLen);
        return -1;
    }

    auto session = std::make_shared<ServerSession>();
    session->nCores = hello.nCores;
    printf("[server] %s session begin, cores=%u\n", TsNow(), hello.nCores);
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
            std::array<int32_t, SERVER_MAX_CORES> statuses{};
            std::array<int32_t, SERVER_MAX_CORES> lastStatuses{};
            lastStatuses.fill(-99);
            for (int i = 0; i < 120 && !sref->released; ++i) {  // 120s 窗口 @1s
                const uint32_t n = sref->nCores;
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
        if (segKind_ == SegKind::SEG_HOST) {
            if (fnHalHostUnregisterEx != nullptr) {
                (void)fnHalHostUnregisterEx(segPtr_, static_cast<uint32_t>(deviceId_), HOST_MEM_MAP_DEV);
            }
            (void)munmap(segPtr_, static_cast<size_t>(segSize_));
        } else {
            (void)fnFree(segPtr_);
        }
        segPtr_ = nullptr;
        segBase_ = 0;
        segSize_ = 0;
    }
    memDesc_.clear();
    memDescLen_ = 0;
}

}  // namespace dsa_rmt
