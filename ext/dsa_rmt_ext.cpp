/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_rmt 单一 pybind 模块：
 *   - client 建链（n_cores 同 EID 独立 endpoint + 逐核注册 + 逐核
 *     make_multi_channel_handle（每 (g,n) 一 endpoint 一实体一通道：port=base+
 *     g*nCh+n / 名 tag[_c<g>[_<n>]] 与 server 对称；Plan B——Jetty 随 endpoint
 *     隔离，同 endpoint 多通道建链实测崩溃）；
 *   - 算子提交绑定（host 层 GatherSubmit/ScatterSubmit + 状态页池原语）。
 *
 * 会话生命周期：link() 建立的 TCP 连接保持至 destroy_link()（服务端以 EOF 判会话
 * 结束）；销毁按建链逆序：multi_channel 句柄 → MemUnreg×nCores →
 * EndpointDestroy×nCores → 关连接。
 */

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <arpa/inet.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/dsa_rmt_link.h"
#include "common/eid_resolver.h"
#include "host/op_launcher.h"
#include "host/ops.h"

#include "asccomm/asccomm_host.h"  // asc::make_multi_channel_handle + hcomm API 链（CANN 标准落位）

namespace py = pybind11;

namespace {

constexpr uint32_t CLI_MAX_CORES = DSA_RMT_MAX_CORES;
constexpr uint32_t CLI_MAX_ENDPOINTS = DSA_RMT_MAX_CORES * DSA_RMT_MAX_CH_PER_CORE;  // 核×每核通道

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

// 通道名：与 server 侧同公式（单通道 tag / 多核 tag_c<g> / 多段 tag_c<g>_<n>）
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

struct DynApi {
    int32_t (*aclrtSetDevice)(int32_t);
    int32_t (*aclrtGetPhyDevIdByLogicDevId)(int32_t, int32_t *);
    HcommResult (*HcommEndpointCreate)(const EndpointDesc *, EndpointHandle *);
    HcommResult (*HcommEndpointDestroy)(EndpointHandle);
    HcommResult (*HcommMemReg)(EndpointHandle, const char *, const CommMem *, HcommMemHandle *);
    HcommResult (*HcommMemUnreg)(EndpointHandle, HcommMemHandle);
    HcommResult (*HcommMemExport)(EndpointHandle, HcommMemHandle, void **, uint32_t *);
    HcommResult (*HcommMemImport)(EndpointHandle, const void *, uint32_t, CommMem *);
};

DynApi g_api{};
EndpointDesc g_localDesc{};
// Plan B（多段路由）：每核 nCh 个独立 endpoint（同 EID；Jetty/SQ 随 endpoint 隔离，
// hcomm 每 endpoint 只能兑现一条通道——实测同 endpoint 双通道建链即崩）。endpoint
// 布局 = 平铺 [g*nCh + n]；每 endpoint 一实体一通道，句柄在实体 offset 0 原位。
EndpointHandle g_endpoints[CLI_MAX_ENDPOINTS]{};
uint32_t g_endpointNum = 0;
uint32_t g_cores = 0;      // 逻辑核数（hello.nCores 语义）
uint32_t g_chPerCore = 1;  // 每核 endpoint/通道数（hello.nChPerCore 语义）
HcommMemHandle g_memHandles[CLI_MAX_ENDPOINTS]{};
uint32_t g_memNum = 0;
asc::multi_channel_handle g_mc[CLI_MAX_ENDPOINTS]{};  // 每核 nCh 个实体（每 endpoint 一个）
uint32_t g_mcNum = 0;
void *g_memDesc = nullptr;  // g=0 的导出 desc（跨 g 一致性由 mem_reg 校验背书）
uint32_t g_memDescLen = 0;
int g_sessionFd = -1;  // 握手连接（会话保活；server 以 EOF 判会话结束）
bool g_inited = false;

template <typename T>
T Sym(void *h, const char *name)
{
    auto fn = reinterpret_cast<T>(dlsym(h, name));
    if (fn == nullptr) {
        throw std::runtime_error(std::string("dlsym ") + name + " failed: " + dlerror());
    }
    return fn;
}

void CloseSessionFd()
{
    if (g_sessionFd >= 0) {
        close(g_sessionFd);
        g_sessionFd = -1;
    }
}

void DestroyMc()
{
    for (uint32_t g = 0; g < g_mcNum; ++g) {
        printf("[cli] %s destroy_multi_channel_handle(core %u) begin\n", TsNow(), g);
        (void)asc::destroy_multi_channel_handle(g_mc[g]);
        printf("[cli] %s destroy_multi_channel_handle(core %u) done\n", TsNow(), g);
        g_mc[g] = 0;
    }
    g_mcNum = 0;
}

}  // namespace

// 初始化：SetDevice → phyId → rootinfo EID → desc（DEVICE+EID+拓扑四元组）→
// 每核 nCh 个 HcommEndpointCreate（同 desc；hcomm 无 EID 判重，ctx/MR 进程级去重）
// ——Plan B：endpoint 平铺 [g*nCh+n]，每 endpoint 恰一通道（Jetty 随 endpoint 隔离）
void CliInit(int deviceId, const std::string &rootinfoPath, const std::string &aclLib,
             const std::string &hcommLib, uint32_t nCores, uint32_t channelsPerCore)
{
    if (g_inited) {
        throw std::runtime_error("client already inited");
    }
    if (nCores == 0 || nCores > CLI_MAX_CORES) {
        throw std::runtime_error("n_cores must be in [1," + std::to_string(CLI_MAX_CORES) + "], got " +
                                 std::to_string(nCores));
    }
    if (channelsPerCore == 0 || channelsPerCore > DSA_RMT_MAX_CH_PER_CORE) {
        throw std::runtime_error("channels_per_core must be in [1," +
                                 std::to_string(DSA_RMT_MAX_CH_PER_CORE) + "], got " +
                                 std::to_string(channelsPerCore));
    }
    const uint32_t epTotal = nCores * channelsPerCore;
    if (epTotal > CLI_MAX_ENDPOINTS) {
        throw std::runtime_error("n_cores*channels_per_core must be <= " + std::to_string(CLI_MAX_ENDPOINTS) +
                                 ", got " + std::to_string(epTotal));
    }
    void *aclLibH = dlopen(aclLib.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (aclLibH == nullptr) {
        throw std::runtime_error(std::string("dlopen acl failed: ") + dlerror());
    }
    void *hcommLibH = dlopen(hcommLib.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (hcommLibH == nullptr) {
        throw std::runtime_error(std::string("dlopen hcomm failed: ") + dlerror());
    }
    g_api.aclrtSetDevice = Sym<decltype(g_api.aclrtSetDevice)>(aclLibH, "aclrtSetDevice");
    g_api.aclrtGetPhyDevIdByLogicDevId =
        Sym<decltype(g_api.aclrtGetPhyDevIdByLogicDevId)>(aclLibH, "aclrtGetPhyDevIdByLogicDevId");
    g_api.HcommEndpointCreate = Sym<decltype(g_api.HcommEndpointCreate)>(hcommLibH, "HcommEndpointCreate");
    g_api.HcommEndpointDestroy = Sym<decltype(g_api.HcommEndpointDestroy)>(hcommLibH, "HcommEndpointDestroy");
    g_api.HcommMemReg = Sym<decltype(g_api.HcommMemReg)>(hcommLibH, "HcommMemReg");
    g_api.HcommMemUnreg = Sym<decltype(g_api.HcommMemUnreg)>(hcommLibH, "HcommMemUnreg");
    g_api.HcommMemExport = Sym<decltype(g_api.HcommMemExport)>(hcommLibH, "HcommMemExport");
    g_api.HcommMemImport = Sym<decltype(g_api.HcommMemImport)>(hcommLibH, "HcommMemImport");

    if (g_api.aclrtSetDevice(deviceId) != 0) {
        throw std::runtime_error("aclrtSetDevice failed, deviceId=" + std::to_string(deviceId));
    }
    int32_t phyId = -1;
    if (g_api.aclrtGetPhyDevIdByLogicDevId(deviceId, &phyId) != 0 || phyId < 0) {
        throw std::runtime_error("aclrtGetPhyDevIdByLogicDevId failed, deviceId=" + std::to_string(deviceId));
    }
    std::array<uint8_t, DSA_RMT_EID_LEN> eid{};
    if (DsaRmtResolveEid(rootinfoPath, static_cast<uint32_t>(phyId), eid) != 0) {
        throw std::runtime_error("EID resolve failed, phyId=" + std::to_string(phyId) +
                                 " rootinfo=" + rootinfoPath);
    }
    printf("[cli] EID resolved, deviceId=%d phyId=%d eid=%s\n", deviceId, phyId,
           DsaRmtEidToString(eid).c_str());

    if (EndpointDescInit(&g_localDesc, 1) != 0) {
        throw std::runtime_error("EndpointDescInit failed");
    }
    g_localDesc.protocol = COMM_PROTOCOL_UBC_CTP;
    g_localDesc.commAddr.type = COMM_ADDR_TYPE_EID;
    memcpy(g_localDesc.commAddr.eid, eid.data(), DSA_RMT_EID_LEN);
    g_localDesc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    g_localDesc.loc.device.devPhyId = static_cast<uint32_t>(phyId);
    auto rtGetDeviceInfo = reinterpret_cast<int32_t (*)(uint32_t, int32_t, int32_t, int64_t *)>(
        dlsym(aclLibH, "rtGetDeviceInfo"));
    if (rtGetDeviceInfo != nullptr) {
        constexpr int32_t kInfoSdid = 26;
        constexpr int32_t kInfoServerId = 27;
        constexpr int32_t kInfoSuperPodId = 28;
        int64_t v = 0;
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSdid, &v) == 0) {
            g_localDesc.loc.device.superDevId = static_cast<uint32_t>(v);
        }
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoServerId, &v) == 0) {
            g_localDesc.loc.device.serverIdx = static_cast<uint32_t>(v);
        }
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSuperPodId, &v) == 0) {
            g_localDesc.loc.device.superPodIdx = static_cast<uint32_t>(v);
        }
        printf("[cli] topology: phyId=%d sdid=%u serverIdx=%u superPodIdx=%u\n", phyId,
               g_localDesc.loc.device.superDevId, g_localDesc.loc.device.serverIdx,
               g_localDesc.loc.device.superPodIdx);
    }
    for (uint32_t i = 0; i < epTotal; ++i) {
        HcommResult ret = g_api.HcommEndpointCreate(&g_localDesc, &g_endpoints[i]);
        if (ret != 0 || g_endpoints[i] == nullptr) {
            for (uint32_t j = 0; j < i; ++j) {
                (void)g_api.HcommEndpointDestroy(g_endpoints[j]);
                g_endpoints[j] = nullptr;
            }
            g_endpointNum = 0;
            throw std::runtime_error("HcommEndpointCreate(ep " + std::to_string(i) + ") ret=" +
                                     std::to_string(ret));
        }
        g_endpointNum = i + 1;
    }
    g_cores = nCores;
    g_chPerCore = channelsPerCore;
    printf("[cli] endpoints ok (same EID, independent Jetty per endpoint), cores=%u ch/core=%u endpoints=%u\n",
           nCores, channelsPerCore, epTotal);
    g_inited = true;
}

py::bytes CliLocalDesc()
{
    return py::bytes(reinterpret_cast<const char *>(&g_localDesc), sizeof(EndpointDesc));
}

// 本地池注册（exchangeAllMems 用）：addr 为 device 指针（tensor.data_ptr()）。
// 每核 endpoint 各自注册同一块 buffer（与 server 逐核注册对称——握手计数相等契约）；
// desc 取 g=0，跨 g 导出长度一致性校验。
void CliMemReg(uint64_t addr, uint64_t size, const std::string &tag)
{
    if (!g_inited || g_memNum != 0) {
        throw std::runtime_error("state error: not inited or already registered");
    }
    CommMem mem{};
    mem.type = COMM_MEM_TYPE_DEVICE;
    mem.addr = reinterpret_cast<void *>(addr);
    mem.size = size;
    for (uint32_t g = 0; g < g_endpointNum; ++g) {
        HcommResult ret = g_api.HcommMemReg(g_endpoints[g], tag.c_str(), &mem, &g_memHandles[g]);
        if (ret != 0 || g_memHandles[g] == nullptr) {
            throw std::runtime_error("MemReg(core " + std::to_string(g) + ") ret=" + std::to_string(ret));
        }
        g_memNum = g + 1;
        void *desc = nullptr;
        uint32_t descLen = 0;
        ret = g_api.HcommMemExport(g_endpoints[g], g_memHandles[g], &desc, &descLen);
        if (ret != 0 || desc == nullptr || descLen == 0) {
            throw std::runtime_error("MemExport(core " + std::to_string(g) + ") ret=" + std::to_string(ret));
        }
        if (g == 0) {
            g_memDesc = desc;
            g_memDescLen = descLen;
        } else if (descLen != g_memDescLen) {
            throw std::runtime_error("mem desc len differs across cores: g0=" + std::to_string(g_memDescLen) +
                                     " g" + std::to_string(g) + "=" + std::to_string(descLen));
        }
    }
}

// 建链（会话入口）：握手（Hello/Welcome，连接保活）→ 逐核导入 server 段 desc →
// 每 (g,n) 一实体：endpoint[g*nCh+n] 上 make_multi_channel_handle（count=1，port=
// base+g*nCh+n，名与 server 对称）。返回 (mc_handles[nCores*nCh], seg_base, seg_size,
// port_base, tag)。每核通道数在 init 期定格（g_chPerCore——endpoint 拓扑静态）。
py::tuple CliLink(const std::string &serverIp, uint16_t serverPort)
{
    if (!g_inited) {
        throw std::runtime_error("not inited");
    }
    if (g_mcNum != 0) {
        throw std::runtime_error("link already established (destroy_link first)");
    }
    if (g_memDesc == nullptr) {
        throw std::runtime_error("mem not registered (mem_reg first)");
    }

    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        throw std::runtime_error("socket failed");
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(serverPort);
    if (inet_pton(AF_INET, serverIp.c_str(), &addr.sin_addr) != 1 || connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        close(fd);
        throw std::runtime_error("connect failed: " + serverIp + ":" + std::to_string(serverPort));
    }
    DsaRmtHello hello{};
    hello.magic = DSA_RMT_MAGIC;
    hello.version = DSA_RMT_VERSION;
    hello.nCores = g_cores;      // 逻辑核数（server 据此 ×nChPerCore 建 endpoint 拓扑）
    hello.nChPerCore = g_chPerCore;
    hello.memDescLen = g_memDescLen;
    memcpy(hello.epDesc, &g_localDesc, sizeof(g_localDesc));
    memcpy(hello.memDesc, g_memDesc, g_memDescLen);
    if (!SendAll(fd, &hello, sizeof(hello))) {
        close(fd);
        throw std::runtime_error("send hello failed");
    }
    DsaRmtWelcome welcome{};
    if (!RecvAll(fd, &welcome, sizeof(welcome))) {
        close(fd);
        throw std::runtime_error("recv welcome failed (server early exit?)");
    }
    if (welcome.magic != DSA_RMT_MAGIC || welcome.version != DSA_RMT_VERSION ||
        welcome.nCores != g_cores || welcome.nChPerCore != g_chPerCore ||
        welcome.memDescLen == 0 ||
        welcome.memDescLen > DSA_RMT_MEM_DESC_MAX || welcome.segBase == 0) {
        close(fd);
        throw std::runtime_error("invalid welcome: magic=0x" + std::to_string(welcome.magic) + " nCores=" +
                                 std::to_string(welcome.nCores) + " nChPerCore=" +
                                 std::to_string(welcome.nChPerCore));
    }
    g_sessionFd = fd;
    const std::string tag(welcome.tag, strnlen(welcome.tag, sizeof(welcome.tag)));
    printf("[cli] handshake ok, server seg=0x%llx size=%llu portBase=%u tag=%s\n",
           static_cast<unsigned long long>(welcome.segBase),
           static_cast<unsigned long long>(welcome.segSize), welcome.portBase, tag.c_str());

    // 逐核导入 server 段 desc（跨 g 解析地址一致性校验——底层假设被打破时显式报错）
    uint64_t addr0 = 0;
    for (uint32_t g = 0; g < g_cores; ++g) {
        CommMem remote{};
        HcommResult ret = g_api.HcommMemImport(g_endpoints[g], welcome.memDesc, welcome.memDescLen, &remote);
        if (ret != 0) {
            CloseSessionFd();
            throw std::runtime_error("MemImport(core " + std::to_string(g) + ") ret=" + std::to_string(ret));
        }
        const uint64_t a = reinterpret_cast<uint64_t>(remote.addr);
        if (g == 0) {
            addr0 = a;
        } else if (a != addr0) {
            CloseSessionFd();
            throw std::runtime_error("remote addr differs across cores: g0=0x" + std::to_string(addr0) + " g" +
                                     std::to_string(g) + "=0x" + std::to_string(a));
        }
    }
    if (addr0 != welcome.segBase) {
        CloseSessionFd();
        throw std::runtime_error("seg base mismatch: welcome=0x" + std::to_string(welcome.segBase) + " import=0x" +
                                 std::to_string(addr0));
    }

    const EndpointDesc *serverDesc = reinterpret_cast<const EndpointDesc *>(welcome.epDesc);
    const uint32_t nCores = g_cores;
    const uint32_t nCh = g_chPerCore;
    std::vector<uint64_t> handles(static_cast<size_t>(nCores) * nCh, 0);
    for (uint32_t g = 0; g < nCores; ++g) {
        for (uint32_t n = 0; n < nCh; ++n) {
            // Plan B：每 (g,n) 一 endpoint 一实体一通道（count=1——Jetty 随 endpoint 隔离，
            // 实测同 endpoint 多通道建链崩溃）
            HcommChannelDesc desc{};
            if (HcommChannelDescInit(&desc, 1) != 0) {
                CloseSessionFd();
                throw std::runtime_error("HcommChannelDescInit failed");
            }
            desc.remoteEndpoint = *serverDesc;
            desc.notifyNum = 1;
            desc.exchangeAllMems = true;
            desc.role = HCOMM_SOCKET_ROLE_CLIENT;
            desc.port = DsaRmtChannelPort(welcome.portBase, g, n, nCh);  // 两侧对称公式
            desc.qos = 0;
            const std::string name = ChannelName(tag, nCores, nCh, g, n);  // 两侧对称命名
            desc.channelName = const_cast<char *>(name.c_str());
            const uint32_t idx = g * nCh + n;
            printf("[cli] %s make_multi_channel_handle(ep %u, port=%u name=%s) enter\n", TsNow(), idx, desc.port,
                   name.c_str());
            HcommResult ret = asc::make_multi_channel_handle(g_endpoints[idx], &desc, 1, &g_mc[idx]);
            printf("[cli] %s make_multi_channel_handle(ep %u) ret=%d\n", TsNow(), idx, ret);
            if (ret != 0 || g_mc[idx] == 0) {
                for (uint32_t j = 0; j < idx; ++j) {  // 失败回滚
                    (void)asc::destroy_multi_channel_handle(g_mc[j]);
                    g_mc[j] = 0;
                }
                g_mcNum = 0;
                CloseSessionFd();
                throw std::runtime_error("make_multi_channel_handle(ep " + std::to_string(idx) + ") ret=" +
                                         std::to_string(ret));
            }
            g_mcNum = idx + 1;
            handles[idx] = g_mc[idx];
        }
    }
    printf("[cli] link ok (per-(core,ch) handles), cores=%u ch/core=%u\n", nCores, nCh);
    return py::make_tuple(handles, welcome.segBase, welcome.segSize, welcome.portBase, tag);
}

// 会话销毁（逆序）：mc 句柄 → MemUnreg×nCores → EndpointDestroy×nCores → 关连接
void CliDestroyLink()
{
    if (!g_inited) {
        return;
    }
    if (g_mcNum != 0) {
        DestroyMc();
    }
    for (uint32_t g = 0; g < g_memNum; ++g) {
        if (g_memHandles[g] != nullptr && g_endpoints[g] != nullptr) {
            (void)g_api.HcommMemUnreg(g_endpoints[g], g_memHandles[g]);
        }
        g_memHandles[g] = nullptr;
    }
    g_memNum = 0;
    g_memDesc = nullptr;
    g_memDescLen = 0;
    for (uint32_t g = 0; g < g_endpointNum; ++g) {
        if (g_endpoints[g] != nullptr) {
            (void)g_api.HcommEndpointDestroy(g_endpoints[g]);
            g_endpoints[g] = nullptr;
        }
    }
    g_endpointNum = 0;
    CloseSessionFd();  // 最后关连接：server 见 EOF 后清理其侧会话
    g_inited = false;
}

// ── 算子绑定（host 层直通） ─────────────────────────────────────────────

void OpsInit(int deviceId, const std::string &fatbinPath, const std::string &rtLib)
{
    dsa_rmt::LauncherInit(deviceId, fatbinPath, rtLib);
}

void OpsClose()
{
    dsa_rmt::LauncherClose();
}

uint64_t OpsAllocStatus(uint32_t count)
{
    return dsa_rmt::AllocStatus(count);
}

uint64_t OpsAllocWorkspace(size_t bytes)
{
    return dsa_rmt::AllocWorkspace(bytes);
}

int64_t OpsPollStatus(uint64_t statusAddr, int64_t timeoutUs)
{
    py::gil_scoped_release release;
    return dsa_rmt::PollStatus(statusAddr, timeoutUs);
}

uint64_t OpsPeekStatus(uint64_t statusAddr)
{
    return dsa_rmt::PeekStatus(statusAddr);
}

void OpsGatherSubmit(uint64_t residentKv, uint64_t residentBlockTable, uint64_t hostBlockTable,
                     uint64_t requestPoolIndices, uint64_t topkTokenPositions, uint64_t residentSlots,
                     uint64_t missMask, uint64_t rmtMultiChannels, uint64_t rmtChannelIdx, uint64_t rmtKvAddr,
                     uint64_t status, uint64_t workspace, uint64_t workspaceBytes, uint32_t numRequests,
                     uint32_t queryCount, uint32_t blockSize, uint32_t kvDim, uint32_t kvElemSize,
                     uint32_t hostPoolCapacity, uint32_t hostTableWidth, uint32_t residentTableWidth,
                     uint32_t hostBlkNum, uint32_t residentBlkNum, uint64_t stream, uint32_t blockDim,
                     uint32_t channelsPerCore)
{
    dsa_rmt::GatherSubmit(residentKv, residentBlockTable, hostBlockTable, requestPoolIndices,
                          topkTokenPositions, residentSlots, missMask, rmtMultiChannels, rmtChannelIdx,
                          rmtKvAddr, status, workspace, workspaceBytes, numRequests, queryCount, blockSize,
                          kvDim, kvElemSize, hostPoolCapacity, hostTableWidth, residentTableWidth, hostBlkNum,
                          residentBlkNum, stream, blockDim, channelsPerCore);
}

void OpsScatterSubmit(uint64_t srcKv, uint64_t srcBlkList, uint64_t dstBlkList, uint64_t rmtMultiChannels,
                      uint64_t rmtChannelIdx, uint64_t rmtKvAddr, uint64_t status, uint32_t blkCnt,
                      uint32_t blockSize, uint32_t kvDim, uint32_t kvElemSize, uint32_t srcBlkNum,
                      uint32_t dstBlkNum, uint64_t stream, uint32_t blockDim)
{
    dsa_rmt::ScatterSubmit(srcKv, srcBlkList, dstBlkList, rmtMultiChannels, rmtChannelIdx,
                           rmtKvAddr, status, blkCnt, blockSize, kvDim, kvElemSize, srcBlkNum,
                           dstBlkNum, stream, blockDim);
}

PYBIND11_MODULE(_dsa_rmt, m)
{
    m.doc() = "dsa_rmt: per-core channel link + gather/scatter remote-memory operators";
    // 建链
    m.def("init", &CliInit, py::arg("device_id"), py::arg("rootinfo") = "/etc/hccl_rootinfo.json",
          py::arg("acl_lib") = "libascendcl.so", py::arg("hcomm_lib") = "libhcomm.so", py::arg("n_cores") = 1,
          py::arg("channels_per_core") = 1);
    m.def("local_desc", &CliLocalDesc);
    m.def("mem_reg", &CliMemReg, py::arg("addr"), py::arg("size"), py::arg("tag") = "dsa_rmt_hbm");
    m.def("link", &CliLink, py::arg("server_ip"), py::arg("server_port"));
    m.def("destroy_link", &CliDestroyLink);
    // 算子
    m.def("ops_init", &OpsInit, py::arg("device_id"), py::arg("fatbin_path"),
          py::arg("rt_lib") = "libascendcl.so");
    m.def("ops_close", &OpsClose);
    m.def("alloc_status", &OpsAllocStatus, py::arg("count"));
    m.def("alloc_workspace", &OpsAllocWorkspace, py::arg("bytes"));
    m.def("poll_status", &OpsPollStatus, py::arg("status_addr"), py::arg("timeout_us") = -1);
    m.def("peek_status", &OpsPeekStatus, py::arg("status_addr"));
    m.def("gather_submit", &OpsGatherSubmit, py::arg("resident_kv"),
           py::arg("resident_block_table"), py::arg("host_block_table"), py::arg("request_pool_indices"),
           py::arg("topk_token_positions"), py::arg("resident_slots"), py::arg("miss_mask"),
           py::arg("rmt_mc_list"), py::arg("rmt_mc_index"), py::arg("rmt_kv_addr"),
           py::arg("status"), py::arg("workspace"), py::arg("workspace_bytes"), py::arg("num_requests"),
           py::arg("query_count"), py::arg("block_size"), py::arg("kv_dim"), py::arg("kv_elem_size"),
            py::arg("host_pool_capacity"), py::arg("host_table_width"), py::arg("resident_table_width"),
            py::arg("host_blk_num"), py::arg("resident_blk_num"), py::arg("stream") = 0,
            py::arg("block_dim") = 1, py::arg("rmt_channels_per_core") = 1);
    m.def("scatter_submit", &OpsScatterSubmit, py::arg("src_kv"),
          py::arg("src_blk_list"), py::arg("dst_blk_list"), py::arg("rmt_mc_list"),
          py::arg("rmt_mc_index"), py::arg("rmt_kv_addr"),
          py::arg("status"), py::arg("blk_cnt"), py::arg("block_size"), py::arg("kv_dim"),
          py::arg("kv_elem_size"), py::arg("src_blk_num"), py::arg("dst_blk_num"), py::arg("stream") = 0,
          py::arg("block_dim") = 1);
}
