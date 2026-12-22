/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto P1 host（双角色：server 持段填 pattern / client 起内核拉取并校验）。
 * 链路机器（EID/端点/注册/交换/建链）平移自 aiv_urma_poc（真机全 PASS）；
 * fatbin 加载与 AIV 下发平移自 resolve_vec harness。
 *
 * server: ./build/poc/wqe_proto --role server --device 0
 * client: ./build/poc/wqe_proto --role client --peer-ip <server_ip> --device 1
 */

#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <vector>

#include "hcomm/hcomm_res.h"
#include "wqe_proto_api.h"
#include "wqe_proto_common.h"
#include "wqe_proto_eid.h"
#include "wqe_proto_tcp.h"

// ── OOB 交换消息（aiv_urma_poc PocExchangeMsg 同构）──
struct WpExchangeMsg {
    uint32_t magic;
    EndpointDesc endpoint;
    uint32_t memDescLen;
    uint16_t hcommPort;
    uint16_t reserved;
};
constexpr uint32_t WP_MSG_MAGIC = 0x57504543;  // "WPEC"
constexpr uint32_t WP_MAX_MEM_DESC = 4096;
constexpr uint64_t WP_PATTERN_K = 0x9E3779B97F4A7C15ULL;
constexpr uint64_t WP_PATTERN_SALT = 0x5A5A00C0FFEE0001ULL;
constexpr uint16_t WP_DEFAULT_OOB_PORT = 27020;
constexpr uint16_t WP_DEFAULT_HCOMM_PORT = 61001;

struct WpOptions {
    std::string role;
    std::string peerIp;
    uint16_t oobPort = WP_DEFAULT_OOB_PORT;
    int32_t device = 0;
    uint16_t hcommPort = WP_DEFAULT_HCOMM_PORT;
    std::string eidHex;
    std::string rootinfo = "/etc/hccl_rootinfo.json";
    uint64_t records = 32768;
    uint64_t recBytes = 1152;
    uint64_t batch = WP_DEFAULT_BATCH;
    uint32_t statusTimeoutSec = 120;
    std::string kernelImage;
};

static void Usage(const char *bin)
{
    printf("usage: %s --role server|client [options]\n"
           "  --peer-ip IP       client: peer server IP (client required)\n"
           "  --oob-port N       P1 TCP out-of-band port (default %u)\n"
           "  --device N         aclrtSetDevice id (default 0)\n"
           "  --hcomm-port N     hcomm channel OOB port (default %u)\n"
           "  --eid 32HEX        override local EID (skip rootinfo)\n"
           "  --rootinfo PATH    rootinfo path (default /etc/hccl_rootinfo.json)\n"
           "  --records N        record count (default 32768)\n"
           "  --rec-bytes N      bytes per record (default 1152, must be multiple of 8)\n"
           "  --batch N          WQE batch size (default 256)\n"
           "  --status-timeout S channel ready wait timeout (default 120s)\n"
           "  --kernel-image PATH fatbin path (default <exe_dir>/wqe_proto_kernel.o)\n",
           bin, WP_DEFAULT_OOB_PORT, WP_DEFAULT_HCOMM_PORT);
}

static bool ParseArgs(int argc, char **argv, WpOptions &opt)
{
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                printf("[wp][ERROR] missing value for %s\n", k.c_str());
                exit(1);
            }
            return argv[++i];
        };
        if (k == "--role") {
            opt.role = next();
        } else if (k == "--peer-ip") {
            opt.peerIp = next();
        } else if (k == "--oob-port") {
            opt.oobPort = static_cast<uint16_t>(atoi(next().c_str()));
        } else if (k == "--device") {
            opt.device = atoi(next().c_str());
        } else if (k == "--hcomm-port") {
            opt.hcommPort = static_cast<uint16_t>(atoi(next().c_str()));
        } else if (k == "--eid") {
            opt.eidHex = next();
        } else if (k == "--rootinfo") {
            opt.rootinfo = next();
        } else if (k == "--records") {
            opt.records = strtoull(next().c_str(), nullptr, 0);
        } else if (k == "--rec-bytes") {
            opt.recBytes = strtoull(next().c_str(), nullptr, 0);
        } else if (k == "--batch") {
            opt.batch = strtoull(next().c_str(), nullptr, 0);
        } else if (k == "--status-timeout") {
            opt.statusTimeoutSec = static_cast<uint32_t>(atoi(next().c_str()));
        } else if (k == "--kernel-image") {
            opt.kernelImage = next();
        } else if (k == "--help" || k == "-h") {
            Usage(argv[0]);
            exit(0);
        } else {
            printf("[wp][ERROR] unknown arg: %s\n", k.c_str());
            Usage(argv[0]);
            return false;
        }
    }
    if (opt.role != "server" && opt.role != "client") {
        printf("[wp][ERROR] --role must be server or client\n");
        return false;
    }
    if (opt.role == "client" && opt.peerIp.empty()) {
        printf("[wp][ERROR] client requires --peer-ip\n");
        return false;
    }
    if (opt.records == 0 || opt.records > 100000000ULL) {
        printf("[wp][ERROR] --records must be in 1..100000000\n");
        return false;
    }
    if (opt.recBytes == 0 || opt.recBytes % 8 != 0 || opt.recBytes > 0xFFFFFFFFULL) {
        printf("[wp][ERROR] --rec-bytes must be a positive multiple of 8 (<= 4G)\n");
        return false;
    }
    if (opt.batch == 0 || opt.batch > 4096) {
        printf("[wp][ERROR] --batch must be in 1..4096\n");
        return false;
    }
    return true;
}

static std::string DefaultKernelImagePath()
{
    char exePath[4096] = {0};
    const ssize_t n = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
    if (n <= 0) {
        return "wqe_proto_kernel.o";
    }
    exePath[n] = '\0';
    std::string dir(exePath);
    const auto pos = dir.find_last_of('/');
    if (pos != std::string::npos) {
        dir.resize(pos);
    }
    return dir + "/wqe_proto_kernel.o";
}

static int ExchangePeerInfo(int fd, const EndpointDesc &localDesc, uint32_t memDescLen, const void *memDesc,
                            uint16_t localHcommPort, EndpointDesc &peerDesc, std::vector<uint8_t> &peerMemDesc,
                            uint16_t &peerHcommPort)
{
    WpExchangeMsg out {};
    out.magic = WP_MSG_MAGIC;
    out.endpoint = localDesc;
    out.memDescLen = memDescLen;
    out.hcommPort = localHcommPort;
    std::vector<uint8_t> sendBuf(sizeof(out) + memDescLen);
    memcpy(sendBuf.data(), &out, sizeof(out));
    memcpy(sendBuf.data() + sizeof(out), memDesc, memDescLen);
    if (WpTcp::SendAll(fd, sendBuf.data(), sendBuf.size()) != 0) {
        printf("[wp][ERROR] oob send peer info failed\n");
        return -1;
    }
    WpExchangeMsg in {};
    if (WpTcp::RecvAll(fd, &in, sizeof(in)) != 0) {
        printf("[wp][ERROR] oob recv peer header failed\n");
        return -1;
    }
    if (in.magic != WP_MSG_MAGIC || in.memDescLen == 0 || in.memDescLen > WP_MAX_MEM_DESC) {
        printf("[wp][ERROR] invalid peer header, magic=0x%x descLen=%u\n", in.magic, in.memDescLen);
        return -1;
    }
    peerMemDesc.resize(in.memDescLen);
    if (WpTcp::RecvAll(fd, peerMemDesc.data(), peerMemDesc.size()) != 0) {
        printf("[wp][ERROR] oob recv peer memDesc failed\n");
        return -1;
    }
    peerDesc = in.endpoint;
    peerHcommPort = in.hcommPort;
    return 0;
}

static void FillPattern(std::vector<uint64_t> &host, uint64_t words)
{
    host.assign(words, 0);
    for (uint64_t i = 0; i < words; i++) {
        host[i] = (i * WP_PATTERN_K) ^ WP_PATTERN_SALT;
    }
}

static int CheckBuffer(WpDynApi &api, void *devBuf, uint64_t size, size_t &firstBadIdx)
{
    std::vector<uint64_t> host(size / sizeof(uint64_t) + 1, 0);
    const int32_t ret = api.aclrtMemcpy(host.data(), host.size() * sizeof(uint64_t), devBuf, size, 2 /*D2H*/);
    if (ret != 0) {
        printf("[wp][ERROR] D2H memcpy failed, ret=%d\n", ret);
        return -1;
    }
    const size_t words = size / sizeof(uint64_t);
    for (size_t i = 0; i < words; i++) {
        const uint64_t expect = (static_cast<uint64_t>(i) * WP_PATTERN_K) ^ WP_PATTERN_SALT;
        if (host[i] != expect) {
            firstBadIdx = i;
            printf("[wp][DEBUG] first mismatch at word %zu: actual=0x%016llx expected=0x%016llx\n", i,
                   (unsigned long long)host[i], (unsigned long long)expect);
            return 1;
        }
    }
    return 0;
}

// fatbin 显式加载（resolve_vec RvLoadFatbin 同款：FromFile+LAZY 优先，CreateBinary 回退）
static int WpLoadKernel(WpDynApi &api, const std::string &imagePath, void *&binHandle, void *&func)
{
    if (!std::ifstream(imagePath).good()) {
        printf("[wp][ERROR] fatbin not found: %s\n", imagePath.c_str());
        return -1;
    }
    int32_t ret = -1;
    if (api.aclrtBinaryLoadFromFile != nullptr) {
        WpBinaryLoadOption loadOpt {};
        loadOpt.type = WP_BINARY_LOAD_OPT_LAZY_LOAD;
        loadOpt.value.isLazyLoad = 1;
        WpBinaryLoadOptions loadOpts {&loadOpt, 1};
        ret = api.aclrtBinaryLoadFromFile(imagePath.c_str(), &loadOpts, &binHandle);
        if (ret == 0 && binHandle != nullptr) {
            printf("[wp] fatbin loaded via aclrtBinaryLoadFromFile(LAZY_LOAD)\n");
        } else {
            printf("[wp][WARN] BinaryLoadFromFile ret=%d, fallback to CreateBinary+BinaryLoad\n", ret);
            binHandle = nullptr;
        }
    }
    if (binHandle == nullptr) {
        std::ifstream file(imagePath, std::ios::binary | std::ios::ate);
        const std::streamoff sz = file.tellg();
        file.seekg(0, std::ios::beg);
        std::vector<char> buf(static_cast<size_t>(sz));
        file.read(buf.data(), sz);
        void *binDesc = api.aclrtCreateBinary(buf.data(), buf.size());
        if (binDesc == nullptr) {
            printf("[wp][ERROR] aclrtCreateBinary failed\n");
            return -1;
        }
        ret = api.aclrtBinaryLoad(binDesc, &binHandle);
        (void)api.aclrtDestroyBinary(binDesc);
        if (ret != 0 || binHandle == nullptr) {
            printf("[wp][ERROR] aclrtBinaryLoad ret=%d\n", ret);
            return -1;
        }
        printf("[wp] fatbin loaded via aclrtCreateBinary+aclrtBinaryLoad\n");
    }
    ret = api.aclrtBinaryGetFunction(binHandle, "wqe_proto", &func);
    if (ret != 0 || func == nullptr) {
        printf("[wp][ERROR] aclrtBinaryGetFunction(wqe_proto) ret=%d（readelf -sW %s 核对符号）\n", ret,
               imagePath.c_str());
        return -1;
    }
    printf("[wp] kernel function ready: wqe_proto\n");
    return 0;
}

// AIV 下发（attr 复刻 CANN acl_rt.h：SCHEM_MODE=1 / TIMEOUT / ENGINE_TYPE=AIV）
static int WpLaunch(WpDynApi &api, void *func, void *stream, void *hostArgs, size_t argsSize)
{
    constexpr uint32_t WP_KERNEL_TIMEOUT_US = 120U * 1000U * 1000U;
    WpLaunchKernelAttr attrs[3] {};
    attrs[0].id = WP_LAUNCH_ATTR_SCHEM_MODE;
    attrs[0].value.schemMode = 1;
    attrs[1].id = WP_LAUNCH_ATTR_TIMEOUT_US;
    attrs[1].value.timeoutUs.timeoutLow = WP_KERNEL_TIMEOUT_US;
    attrs[1].value.timeoutUs.timeoutHigh = 0;
    attrs[2].id = WP_LAUNCH_ATTR_ENGINE_TYPE;
    attrs[2].value.engineType = WP_ENGINE_TYPE_AIV;
    WpLaunchKernelCfg cfg {attrs, 3};
    return api.aclrtLaunchKernelWithHostArgs(func, 1, stream, &cfg, hostArgs, argsSize, nullptr, 0);
}

// 本端 EndpointDesc 构建（server_link.cpp 同源：UBC_CTP + EID + DEVICE loc + 拓扑尽力）
static int BuildLocalDesc(WpDynApi &api, int32_t deviceId, const std::array<uint8_t, WP_EID_LEN> &eid,
                          EndpointDesc &desc)
{
    if (EndpointDescInit(&desc, 1) != 0) {
        return -1;
    }
    desc.protocol = COMM_PROTOCOL_UBC_CTP;
    desc.commAddr.type = COMM_ADDR_TYPE_EID;
    memcpy(desc.commAddr.eid, eid.data(), WP_EID_LEN);
    desc.loc.locType = ENDPOINT_LOC_TYPE_DEVICE;
    int32_t phyId = deviceId;
    if (api.aclrtGetPhyDevIdByLogicDevId != nullptr) {
        (void)api.aclrtGetPhyDevIdByLogicDevId(deviceId, &phyId);
    }
    desc.loc.device.devPhyId = static_cast<uint32_t>(phyId);
    auto rtGetDeviceInfo = reinterpret_cast<int32_t (*)(uint32_t, int32_t, int32_t, int64_t *)>(
        reinterpret_cast<void *>(api.rtGetDeviceInfo));
    if (rtGetDeviceInfo != nullptr) {
        constexpr int32_t kInfoSdid = 26;
        constexpr int32_t kInfoServerId = 27;
        constexpr int32_t kInfoSuperPodId = 28;
        int64_t v = 0;
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSdid, &v) == 0) {
            desc.loc.device.superDevId = static_cast<uint32_t>(v);
        }
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoServerId, &v) == 0) {
            desc.loc.device.serverIdx = static_cast<uint32_t>(v);
        }
        if (rtGetDeviceInfo(static_cast<uint32_t>(deviceId), 0, kInfoSuperPodId, &v) == 0) {
            desc.loc.device.superPodIdx = static_cast<uint32_t>(v);
        }
    }
    printf("[wp] local desc ok, device=%d phyId=%d eid=%s\n", deviceId, phyId, WpEidToString(eid).c_str());
    return 0;
}

int main(int argc, char **argv)
{
    WpOptions opt;
    if (!ParseArgs(argc, argv, opt)) {
        return 1;
    }
    if (opt.kernelImage.empty()) {
        opt.kernelImage = DefaultKernelImagePath();
    }
    const char *ascendHomeEnv = getenv("ASCEND_HOME_PATH");
    if (ascendHomeEnv == nullptr || ascendHomeEnv[0] == '\0') {
        printf("[wp][ERROR] ASCEND_HOME_PATH not set, please source CANN set_env.sh first\n");
        return 1;
    }
    const std::string ascendHome = ascendHomeEnv;

    WpDynApi api {};
    if (WpLoadApi(api, ascendHome) != 0) {
        return 1;
    }
    if (api.aclInit(nullptr) != 0) {
        printf("[wp][ERROR] aclInit failed\n");
        return 1;
    }
    if (api.aclrtSetDevice(opt.device) != 0) {
        printf("[wp][ERROR] aclrtSetDevice(%d) failed\n", opt.device);
        return 1;
    }

    // ── EID 解析 ──
    int32_t phyId = opt.device;
    if (api.aclrtGetPhyDevIdByLogicDevId != nullptr) {
        if (api.aclrtGetPhyDevIdByLogicDevId(opt.device, &phyId) != 0 || phyId < 0) {
            printf("[wp][ERROR] aclrtGetPhyDevIdByLogicDevId failed, device=%d\n", opt.device);
            return 1;
        }
    }
    std::array<uint8_t, WP_EID_LEN> eid {};
    if (WpGetEid(opt.eidHex, opt.rootinfo, static_cast<uint32_t>(phyId), eid) != 0) {
        return 1;
    }
    EndpointDesc localDesc {};
    if (BuildLocalDesc(api, opt.device, eid, localDesc) != 0) {
        return 1;
    }

    // ── 本端内存：server=远端段（预填 pattern）；client=本地拉取目的 ──
    const uint64_t bufBytes = opt.records * opt.recBytes;
    void *devBuf = nullptr;
    if (api.aclrtMalloc(&devBuf, bufBytes, 0) != 0 || devBuf == nullptr) {
        printf("[wp][ERROR] aclrtMalloc failed, bytes=%llu\n", (unsigned long long)bufBytes);
        return 1;
    }
    EndpointHandle ep = nullptr;
    HcommMemHandle memH = nullptr;
    void *memDesc = nullptr;
    uint32_t memDescLen = 0;
    if (api.HcommEndpointCreate(&localDesc, &ep) != 0 || ep == nullptr) {
        printf("[wp][ERROR] HcommEndpointCreate failed\n");
        return 1;
    }
    {
        CommMem mem {};
        mem.type = COMM_MEM_TYPE_DEVICE;
        mem.addr = devBuf;
        mem.size = bufBytes;
        if (api.HcommMemReg(ep, "wqe_proto_seg", &mem, &memH) != 0 || memH == nullptr) {
            printf("[wp][ERROR] HcommMemReg failed\n");
            return 1;
        }
        if (api.HcommMemExport(ep, memH, &memDesc, &memDescLen) != 0 || memDesc == nullptr || memDescLen == 0 ||
            memDescLen > WP_MAX_MEM_DESC) {
            printf("[wp][ERROR] HcommMemExport failed\n");
            return 1;
        }
    }

    // ── TCP 带外交换 ──
    std::string tcpErr;
    int fd = -1;
    if (opt.role == "server") {
        fd = WpTcp::ListenAndAccept(opt.oobPort, tcpErr);
    } else {
        fd = WpTcp::Connect(opt.peerIp, opt.oobPort, tcpErr);
    }
    if (fd < 0) {
        printf("[wp][ERROR] tcp failed: %s\n", tcpErr.c_str());
        return 1;
    }
    printf("[wp] oob %s connected\n", opt.role.c_str());

    EndpointDesc peerDesc {};
    std::vector<uint8_t> peerMemDesc;
    uint16_t peerHcommPort = 0;
    if (ExchangePeerInfo(fd, localDesc, memDescLen, memDesc, opt.hcommPort, peerDesc, peerMemDesc,
                         peerHcommPort) != 0) {
        return 1;
    }
    printf("[wp] oob exchange done, peer hcomm port=%u\n", peerHcommPort);

    CommMem remoteMem {};
    if (api.HcommMemImport(ep, peerMemDesc.data(), static_cast<uint32_t>(peerMemDesc.size()), &remoteMem) != 0) {
        printf("[wp][ERROR] HcommMemImport failed\n");
        return 1;
    }

    // ── 通道建立（两侧对称：role/port/name/remoteEndpoint/exchangeAllMems）──
    ChannelHandle channel = 0;
    {
        HcommChannelDesc chDesc {};
        if (HcommChannelDescInit(&chDesc, 1) != 0) {
            return 1;
        }
        chDesc.remoteEndpoint = peerDesc;
        chDesc.notifyNum = 1;
        chDesc.exchangeAllMems = true;
        chDesc.role = (opt.role == "server") ? HCOMM_SOCKET_ROLE_SERVER : HCOMM_SOCKET_ROLE_CLIENT;
        chDesc.port = peerHcommPort;  // 两侧对称：server 监听 / client 连接同一端口
        chDesc.qos = 0;
        const std::string name = "wqe_proto";
        chDesc.channelName = const_cast<char *>(name.c_str());
        const int64_t t0 = time(nullptr);
        HcommResult cr = api.HcommChannelCreate(ep, COMM_ENGINE_AIV, &chDesc, 1, &channel);
        printf("[wp] HcommChannelCreate(role=%s port=%u name=%s) ret=%d\n", opt.role.c_str(), peerHcommPort,
               name.c_str(), cr);
        if (cr != 0) {
            return 1;
        }
        int32_t status = -99;
        for (uint32_t i = 0; i < opt.statusTimeoutSec; ++i) {
            (void)api.HcommChannelGetStatus(&channel, 1, &status);
            if (status == 0) {
                break;
            }
            if (status >= 2) {  // 0=READY 1=IN_PROGRESS >=2=FAIL（PoC 数值语义，vendored 头无命名常量）
                printf("[wp][ERROR] channel terminal status=%d\n", status);
                return 1;
            }
            printf("[wp] channel status=%d (0=READY), waiting ...\n", status);
            sleep(1);
        }
        if (status != 0) {
            printf("[wp][ERROR] channel not ready in %us, last status=%d\n", opt.statusTimeoutSec, status);
            return 1;
        }
        printf("[wp] channel READY in %lds\n", static_cast<long>(time(nullptr) - t0));
    }

    int rc = 0;
    if (opt.role == "server") {
        // ── server：段内预填 pattern，等待 client 完成信号 ──
        {
            std::vector<uint64_t> pattern;
            FillPattern(pattern, bufBytes / sizeof(uint64_t));
            if (api.aclrtMemcpy(devBuf, bufBytes, pattern.data(), bufBytes, 1 /*H2D*/) != 0) {
                printf("[wp][ERROR] pattern H2D failed\n");
                rc = 1;
            } else {
                printf("[wp] server segment filled (%llu bytes), waiting for client ...\n",
                       (unsigned long long)bufBytes);
            }
        }
        char sig = 0;
        while (recv(fd, &sig, 1, 0) > 0) {
        }
        printf("[wp] server got client eof (sig=%c), cleanup\n", sig);
    } else {
        // ── client：载 fatbin → 起内核 → 校验 → 报告 ──
        void *binHandle = nullptr;
        void *func = nullptr;
        if (WpLoadKernel(api, opt.kernelImage, binHandle, func) != 0) {
            rc = 1;
        }
        void *statusBuf = nullptr;
        if (rc == 0 && api.aclrtMalloc(&statusBuf, 256, 0) != 0) {
            printf("[wp][ERROR] status alloc failed\n");
            rc = 1;
        }
        if (rc == 0) {
            (void)api.aclrtMemset(statusBuf, 256, 0, 256);
            (void)api.aclrtMemset(devBuf, bufBytes, 0, bufBytes);
            void *stream = nullptr;
            (void)api.aclrtCreateStream(&stream);
            uint64_t kargs[8] = {0};  // 7 参数 + overflow 尾槽
            kargs[0] = reinterpret_cast<uint64_t>(channel);
            kargs[1] = reinterpret_cast<uint64_t>(devBuf);        // localBase（拉取目的）
            kargs[2] = reinterpret_cast<uint64_t>(remoteMem.addr);  // remoteBase（远端源）
            kargs[3] = opt.recBytes;
            kargs[4] = opt.records;
            kargs[5] = reinterpret_cast<uint64_t>(statusBuf);
            kargs[6] = opt.batch;
            const int64_t t0 = time(nullptr);
            const int32_t lr = WpLaunch(api, func, stream, kargs, sizeof(kargs));
            if (lr != 0) {
                printf("[wp][ERROR] aclrtLaunchKernelWithHostArgs ret=%d\n", lr);
                rc = 1;
            } else if (api.aclrtSynchronizeStream(stream) != 0) {
                printf("[wp][ERROR] aclrtSynchronizeStream failed\n");
                rc = 1;
            } else {
                const double wallSec = difftime(time(nullptr), t0);
                uint64_t status[32] = {0};
                (void)api.aclrtMemcpy(status, 256, statusBuf, 256, 2 /*D2H*/);
                if (status[13] != WP_STATUS_MAGIC) {
                    printf("[wp][ERROR] status magic mismatch: 0x%llx（状态页未写回？）\n",
                           (unsigned long long)status[13]);
                    rc = 1;
                } else {
                    // ── 几何 + 取证：无条件打印（失败路径更需要）──
                    const uint32_t sqDepth = static_cast<uint32_t>(status[1]);
                    const uint32_t cqDepth = static_cast<uint32_t>(status[2]);
                    const uint32_t wqeSize = static_cast<uint32_t>(status[3] & 0xFFFFU);
                    const uint32_t cqeSize = static_cast<uint32_t>((status[3] >> 16U) & 0xFFFFU);
                    printf("[wp] geometry: sqDepth=%u cqDepth=%u wqeSize=%u cqeSize=%u batch=%llu\n", sqDepth,
                           cqDepth, wqeSize, cqeSize, (unsigned long long)opt.batch);
                    if (status[16] == WP_FORENSIC_MAGIC) {
                        printf("[wp] forensic addrs: sqVa=0x%llx win=0x%llx dbVa=0x%llx cqVa=0x%llx\n",
                               (unsigned long long)status[17], (unsigned long long)status[18],
                               (unsigned long long)status[19], (unsigned long long)status[20]);
                        printf("[wp] forensic addrs: head=0x%llx sqTail=0x%llx cqDb=0x%llx cqTail=0x%llx\n",
                               (unsigned long long)status[21], (unsigned long long)status[22],
                               (unsigned long long)status[23], (unsigned long long)status[24]);
                        printf("[wp] forensic last: headVal=0x%llx cqConsume=%u head0=%u winW0=0x%llx nReg=%u\n",
                               (unsigned long long)status[25], static_cast<uint32_t>(status[26]),
                               static_cast<uint32_t>(status[27]), (unsigned long long)status[28],
                               static_cast<uint32_t>(status[29]));
                        // ── 三区域 D2H dump：判定 MTE3 落地与否 ──
                        auto dumpRegion = [&](const char *tag, uint64_t dev, uint32_t bytes, uint64_t &first) {
                            uint64_t buf[16] = {0};
                            const uint32_t n = (bytes / 8U > 16U) ? 16U : (bytes / 8U);
                            const int32_t mr =
                                api.aclrtMemcpy(buf, n * 8U, reinterpret_cast<void *>(dev), n * 8U, 2 /*D2H*/);
                            first = buf[0];
                            printf("[wp] dump[%s] @0x%llx (%uB) memcpy ret=%d\n", tag, (unsigned long long)dev,
                                   n * 8U, mr);
                            for (uint32_t w = 0; w < n; ++w) {
                                printf("[wp]   +0x%02x: 0x%016llx\n", w * 8U, (unsigned long long)buf[w]);
                            }
                            return mr;
                        };
                        const uint32_t lastHead0 = static_cast<uint32_t>(status[27]);
                        const uint32_t lastCq = static_cast<uint32_t>(status[26]);
                        uint64_t gotRingW0 = 0;
                        uint64_t gotWinW0 = 0;
                        uint64_t gotCqeW0 = 0;
                        const uint32_t ringSlot = (sqDepth != 0U) ? (lastHead0 & (sqDepth - 1U)) : 0U;
                        const uint32_t cqeSlot = (cqDepth != 0U) ? (lastCq & (cqDepth - 1U)) : 0U;
                        (void)dumpRegion("SQ ring slot", status[17] + wqeSize * ringSlot, 64, gotRingW0);
                        (void)dumpRegion("doorbell window", status[18], 128, gotWinW0);
                        (void)dumpRegion("CQE slot", status[20] + cqeSize * cqeSlot, 32, gotCqeW0);
                        // 期望值对比（窗口 w0 = 取证 [28]；环首 WQE w0 = 常规公式）
                        const uint64_t expWinW0 = status[28];
                        const uint64_t owner =
                            ((static_cast<uint64_t>(lastHead0) & sqDepth) == 0ULL) ? 1ULL : 0ULL;
                        const uint64_t expRingW0 = (static_cast<uint64_t>(lastHead0 + 1U) & 0xFFFFU) |
                                                   (WP_WQE_CQE_BIT << 16U) | (1ULL << 28U) | (1ULL << 29U) |
                                                   (owner << 31U) | (static_cast<uint64_t>(WP_OP_READ) << 40U);
                        printf("[wp] forensic match: ring w0 %s (exp 0x%016llx) | window w0 %s (exp 0x%016llx)\n",
                               (gotRingW0 == expRingW0) ? "MATCH" : "MISS",
                               (unsigned long long)expRingW0, (gotWinW0 == expWinW0) ? "MATCH" : "MISS",
                               (unsigned long long)expWinW0);
                        printf("[wp] forensic cqe: w0=0x%016llx (0=处女槽，引擎未产出)\n",
                               (unsigned long long)gotCqeW0);
                    } else {
                        printf("[wp][WARN] forensic magic mismatch: 0x%llx（取证页未写回？）\n",
                               (unsigned long long)status[16]);
                    }
                    if (status[0] != 0) {
                        printf("[wp][ERROR] kernel failed: status=0x%llx forensic=0x%llx\n",
                               (unsigned long long)status[0], (unsigned long long)status[14]);
                        rc = 1;
                    } else {
                        const double denom = static_cast<double>(opt.records);
                        auto nsPer = [&](uint64_t cyc) { return static_cast<double>(cyc) / denom; };
                        printf("[wp] phases ns/rec: constr=%.1f ship=%.1f bell=%.1f poll=%.1f | loop=%.1f\n",
                               nsPer(status[4]), nsPer(status[5]), nsPer(status[6]), nsPer(status[7]),
                               nsPer(status[8]));
                        const double rate = opt.records / nsPer(status[8]) / 1000.0;  // k rec/s → M/s
                        printf("[wp] rate = %.2f M rec/s（wall %.0fs, batches=%llu, cqes=%llu, sqTail=%u）\n", rate,
                               wallSec, (unsigned long long)status[10], (unsigned long long)status[11],
                               static_cast<uint32_t>(status[12]));
                        // 数据校验
                        size_t badIdx = 0;
                        const int chk = CheckBuffer(api, devBuf, bufBytes, badIdx);
                        if (chk != 0) {
                            printf("[wp] verify: %s（首错字 %zu）\n", (chk == 1) ? "FAIL" : "ERROR", badIdx);
                            rc = 1;
                        } else {
                            printf("[wp] verify: PASS（%llu 字全对）\n", (unsigned long long)(bufBytes / 8));
                        }
                        printf("[wp] P1 VERDICT: %s（rate=%.2f M/s %s 15.2M/s 门槛）\n",
                               (rc == 0 && rate >= 15.2) ? "PASS" : "FAIL", rate, (rate >= 15.2) ? ">=" : "<");
                    }
                }
            }
            (void)api.aclrtDestroyStream(stream);
        }
        if (statusBuf != nullptr) {
            (void)api.aclrtFree(statusBuf);
        }
        if (binHandle != nullptr) {
            (void)api.aclrtBinaryUnLoad(binHandle);
        }
        const char sig = (rc == 0) ? 'D' : 'F';
        (void)WpTcp::SendAll(fd, &sig, 1);
    }

    // ── 清理（对称逆序）──
    if (channel != 0) {
        (void)api.HcommChannelDestroy(&channel, 1);
    }
    (void)api.HcommMemUnimport(ep, peerMemDesc.data(), static_cast<uint32_t>(peerMemDesc.size()));
    if (memH != nullptr) {
        (void)api.HcommMemUnreg(ep, memH);
    }
    if (ep != nullptr) {
        (void)api.HcommEndpointDestroy(ep);
    }
    (void)api.aclrtFree(devBuf);
    WpTcp::Close(fd);
    (void)api.aclrtResetDevice(opt.device);
    printf("[wp] %s done rc=%d\n", opt.role.c_str(), rc);
    return rc;
}
