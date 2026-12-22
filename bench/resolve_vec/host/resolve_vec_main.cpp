/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * AIV-Direct 向量解析链微基准 host（纯 C++，dlopen/dlsym，fatbin 显式加载 + AIV 下发）。
 * 工程纪律平移自 aiv_urma_poc（方案 B）：
 *   - 只 dlopen libascendcl.so（aclrt* 与 rt* 内部符号均由其导出）
 *   - aclrtBinaryLoadFromFile(LAZY_LOAD) 优先，回退 CreateBinary+BinaryLoad 内存路径
 *   - aclrtLaunchKernelWithHostArgs：attr SCHEM_MODE=1 / TIMEOUT_US / ENGINE_TYPE=AIV
 *   - hostArgs 拍平 u64 槽 + 8B overflow 尾槽
 * 数据构造保真：token/slot 随机（[0,rowW)<<bs | [0,bs)），miss 编码于 token=-1；
 * seq 模式 = 块内命中 token 的 srcLogical 升序（顺序收集控制组）。
 * 参照实现全量比对 WQE 词平面（8 平面 × hits）——GatherMask/偏移/收集任一环错都现形。
 */

#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "resolve_vec_common.h"

// ───────── 显式 kernel 下发类型（取值复刻 CANN 开源 acl_rt.h，PoC 同源）─────────
constexpr int32_t RV_LAUNCH_ATTR_SCHEM_MODE = 1;
constexpr int32_t RV_LAUNCH_ATTR_ENGINE_TYPE = 3;
constexpr int32_t RV_LAUNCH_ATTR_TIMEOUT_US = 8;
constexpr int32_t RV_BINARY_LOAD_OPT_LAZY_LOAD = 1;
constexpr int32_t RV_ENGINE_TYPE_AIV = 1;

union RvBinaryLoadOptionValue {
    uint32_t isLazyLoad;
    uint32_t magic;
    int32_t cpuKernelMode;
    uint32_t rsv[4];
};
struct RvBinaryLoadOption {
    int32_t type;
    RvBinaryLoadOptionValue value;
};
struct RvBinaryLoadOptions {
    RvBinaryLoadOption *options;
    size_t numOpt;
};
struct RvTimeoutUs {
    uint32_t timeoutLow;
    uint32_t timeoutHigh;
};
union RvLaunchKernelAttrValue {
    uint8_t schemMode;
    int32_t engineType;
    RvTimeoutUs timeoutUs;
    uint32_t rsv[4];
};
struct RvLaunchKernelAttr {
    int32_t id;
    RvLaunchKernelAttrValue value;
};
struct RvLaunchKernelCfg {
    RvLaunchKernelAttr *attrs;
    size_t numAttrs;
};

struct RvDynApi {
    int32_t (*aclInit)(const char *);
    int32_t (*aclrtSetDevice)(int32_t);
    int32_t (*aclrtResetDevice)(int32_t);
    int32_t (*aclrtMalloc)(void **, size_t, int32_t);
    int32_t (*aclrtFree)(void *);
    int32_t (*aclrtMemcpy)(void *, size_t, const void *, size_t, int32_t);
    int32_t (*aclrtMemset)(void *, size_t, int32_t, size_t);
    int32_t (*aclrtCreateStream)(void **);
    int32_t (*aclrtDestroyStream)(void *);
    int32_t (*aclrtSynchronizeStream)(void *);
    void *(*aclrtCreateBinary)(const void *, size_t);
    int32_t (*aclrtDestroyBinary)(void *);
    int32_t (*aclrtBinaryLoad)(const void *, void **);
    int32_t (*aclrtBinaryLoadFromFile)(const char *, RvBinaryLoadOptions *, void **);
    int32_t (*aclrtBinaryUnLoad)(void *);
    int32_t (*aclrtBinaryGetFunction)(const void *, const char *, void **);
    int32_t (*aclrtLaunchKernelWithHostArgs)(void *, uint32_t, void *, RvLaunchKernelCfg *, void *, size_t, void *,
                                              size_t);
};

#define RV_DLSYM(var, handle, name)                                                                           \
    do {                                                                                                      \
        (var) = reinterpret_cast<decltype(var)>(dlsym((handle), (name)));                                     \
        if ((var) == nullptr) {                                                                               \
            printf("[rv][ERROR] dlsym %s failed: %s\n", (name), dlerror());                                   \
            return -1;                                                                                        \
        }                                                                                                     \
    } while (0)

// 可选符号：部分 CANN 版本未导出（PoC 同款），缺失时 RvLoadFatbin 走 CreateBinary 回退
#define RV_DLSYM_OPT(var, handle, name)                                                                       \
    do {                                                                                                      \
        (var) = reinterpret_cast<decltype(var)>(dlsym((handle), (name)));                                     \
        if ((var) == nullptr) {                                                                               \
            printf("[rv][WARN] dlsym %s not exported, fallback path will be used\n", (name));                 \
        }                                                                                                     \
    } while (0)

static int RvLoadApi(RvDynApi &api, const std::string &ascendHome)
{
    void *aclHandle = dlopen((ascendHome + "/lib64/libascendcl.so").c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (aclHandle == nullptr) {
        printf("[rv][ERROR] dlopen libascendcl.so failed: %s\n", dlerror());
        return -1;
    }
    RV_DLSYM(api.aclInit, aclHandle, "aclInit");
    RV_DLSYM(api.aclrtSetDevice, aclHandle, "aclrtSetDevice");
    RV_DLSYM(api.aclrtResetDevice, aclHandle, "aclrtResetDevice");
    RV_DLSYM(api.aclrtMalloc, aclHandle, "aclrtMalloc");
    RV_DLSYM(api.aclrtFree, aclHandle, "aclrtFree");
    RV_DLSYM(api.aclrtMemcpy, aclHandle, "aclrtMemcpy");
    RV_DLSYM(api.aclrtMemset, aclHandle, "aclrtMemset");
    RV_DLSYM(api.aclrtCreateStream, aclHandle, "aclrtCreateStream");
    RV_DLSYM(api.aclrtDestroyStream, aclHandle, "aclrtDestroyStream");
    RV_DLSYM(api.aclrtSynchronizeStream, aclHandle, "aclrtSynchronizeStream");
    RV_DLSYM(api.aclrtCreateBinary, aclHandle, "aclrtCreateBinary");
    RV_DLSYM(api.aclrtDestroyBinary, aclHandle, "aclrtDestroyBinary");
    RV_DLSYM(api.aclrtBinaryLoad, aclHandle, "aclrtBinaryLoad");
    RV_DLSYM_OPT(api.aclrtBinaryLoadFromFile, aclHandle, "aclrtBinaryLoadFromFile");
    RV_DLSYM(api.aclrtBinaryUnLoad, aclHandle, "aclrtBinaryUnLoad");
    RV_DLSYM(api.aclrtBinaryGetFunction, aclHandle, "aclrtBinaryGetFunction");
    RV_DLSYM(api.aclrtLaunchKernelWithHostArgs, aclHandle, "aclrtLaunchKernelWithHostArgs");
    printf("[rv] libascendcl symbols loaded\n");
    return 0;
}

static int RvLoadFatbin(RvDynApi &api, const std::string &imagePath, void *&binHandle, void *&func)
{
    if (!std::ifstream(imagePath).good()) {
        printf("[rv][ERROR] fatbin not found: %s\n", imagePath.c_str());
        return -1;
    }
    int32_t ret = -1;
    if (api.aclrtBinaryLoadFromFile != nullptr) {
        RvBinaryLoadOption loadOpt {};
        loadOpt.type = RV_BINARY_LOAD_OPT_LAZY_LOAD;
        loadOpt.value.isLazyLoad = 1;
        RvBinaryLoadOptions loadOpts {&loadOpt, 1};
        ret = api.aclrtBinaryLoadFromFile(imagePath.c_str(), &loadOpts, &binHandle);
        if (ret == 0) {
            printf("[rv] fatbin loaded via aclrtBinaryLoadFromFile(LAZY_LOAD)\n");
        } else {
            printf("[rv][WARN] BinaryLoadFromFile ret=%d, fallback to CreateBinary+BinaryLoad\n", ret);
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
            printf("[rv][ERROR] aclrtCreateBinary failed\n");
            return -1;
        }
        ret = api.aclrtBinaryLoad(binDesc, &binHandle);
        (void)api.aclrtDestroyBinary(binDesc);
        if (ret != 0) {
            printf("[rv][ERROR] aclrtBinaryLoad ret=%d\n", ret);
            return -1;
        }
        printf("[rv] fatbin loaded via aclrtCreateBinary+aclrtBinaryLoad\n");
    }
    ret = api.aclrtBinaryGetFunction(binHandle, "resolve_vec", &func);
    if (ret != 0 || func == nullptr) {
        printf("[rv][ERROR] aclrtBinaryGetFunction(resolve_vec) ret=%d（fatbin 符号检查：readelf -sW %s）\n",
               ret, imagePath.c_str());
        return -1;
    }
    return 0;
}

static int RvLaunch(RvDynApi &api, void *func, void *stream, void *hostArgs, size_t argsSize)
{
    constexpr uint32_t RV_KERNEL_TIMEOUT_US = 60U * 1000U * 1000U;
    RvLaunchKernelAttr attrs[3] {};
    attrs[0].id = RV_LAUNCH_ATTR_SCHEM_MODE;
    attrs[0].value.schemMode = 1;
    attrs[1].id = RV_LAUNCH_ATTR_TIMEOUT_US;
    attrs[1].value.timeoutUs.timeoutLow = RV_KERNEL_TIMEOUT_US;
    attrs[1].value.timeoutUs.timeoutHigh = 0;
    attrs[2].id = RV_LAUNCH_ATTR_ENGINE_TYPE;
    attrs[2].value.engineType = RV_ENGINE_TYPE_AIV;
    RvLaunchKernelCfg cfg {attrs, 3};
    return api.aclrtLaunchKernelWithHostArgs(func, 1, stream, &cfg, hostArgs, argsSize, nullptr, 0);
}

// ───────── 数据构造与参照实现 ─────────
struct RvOptions {
    int32_t device = 1;
    uint64_t pairs = 65536;
    double hitRate = 0.5;
    uint64_t rowW = 512;
    uint64_t bs = 16;
    uint64_t recBytes = 1152;
    uint64_t repeats = 100;
    bool patternSeq = false;
    std::string kernelImage;
};

static void RvUsage(const char *prog)
{
    printf("Usage: %s [--device N] [--pairs N] [--hit-rate F] [--row-w N] [--bs N] [--rec-bytes N]\n"
           "           [--repeats N] [--pattern random|seq] [--kernel-image <path>]\n"
           "  defaults: device=1 pairs=65536 hit-rate=0.5 row-w=512 bs=16 rec-bytes=1152 repeats=100 pattern=random\n",
           prog);
}

static bool RvParseArgs(int argc, char **argv, RvOptions &opt)
{
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (k == "--device") {
            opt.device = atoi(next().c_str());
        } else if (k == "--pairs") {
            opt.pairs = strtoull(next().c_str(), nullptr, 10);
        } else if (k == "--hit-rate") {
            opt.hitRate = atof(next().c_str());
        } else if (k == "--row-w") {
            opt.rowW = strtoull(next().c_str(), nullptr, 10);
        } else if (k == "--bs") {
            opt.bs = strtoull(next().c_str(), nullptr, 10);
        } else if (k == "--rec-bytes") {
            opt.recBytes = strtoull(next().c_str(), nullptr, 10);
        } else if (k == "--repeats") {
            opt.repeats = strtoull(next().c_str(), nullptr, 10);
        } else if (k == "--pattern") {
            opt.patternSeq = (next() == "seq");
        } else if (k == "--kernel-image") {
            opt.kernelImage = next();
        } else {
            RvUsage(argv[0]);
            return false;
        }
    }
    if (opt.pairs == 0 || (opt.pairs % RV_BLK) != 0) {
        printf("[rv][ERROR] --pairs must be a positive multiple of %u\n", RV_BLK);
        return false;
    }
    if (opt.rowW == 0 || opt.bs == 0 || (opt.bs & (opt.bs - 1)) != 0) {
        printf("[rv][ERROR] --row-w/--bs must be positive (bs power of two)\n");
        return false;
    }
    if (opt.hitRate <= 0.0 || opt.hitRate > 1.0) {
        printf("[rv][ERROR] --hit-rate must be in (0, 1]\n");
        return false;
    }
    return true;
}

int main(int argc, char **argv)
{
    RvOptions opt;
    if (!RvParseArgs(argc, argv, opt)) {
        return 1;
    }
    if (opt.kernelImage.empty()) {
        // 默认：可执行文件同目录下的 resolve_vec_kernel.o（build.sh 拷贝落位）
        std::string self = argv[0];
        const size_t slash = self.find_last_of('/');
        opt.kernelImage = (slash == std::string::npos) ? "resolve_vec_kernel.o"
                                                       : self.substr(0, slash + 1) + "resolve_vec_kernel.o";
    }
    const char *ascendHomeEnv = getenv("ASCEND_HOME_PATH");
    if (ascendHomeEnv == nullptr || ascendHomeEnv[0] == '\0') {
        printf("[rv][ERROR] ASCEND_HOME_PATH not set, please source CANN set_env.sh first\n");
        return 1;
    }
    const std::string ascendHome = ascendHomeEnv;

    RvDynApi api {};
    if (RvLoadApi(api, ascendHome) != 0) {
        return 1;
    }
    if (api.aclInit(nullptr) != 0) {
        printf("[rv][ERROR] aclInit failed\n");
        return 1;
    }
    if (api.aclrtSetDevice(opt.device) != 0) {
        printf("[rv][ERROR] aclrtSetDevice(%d) failed\n", opt.device);
        return 1;
    }

    void *binHandle = nullptr;
    void *func = nullptr;
    if (RvLoadFatbin(api, opt.kernelImage, binHandle, func) != 0) {
        (void)api.aclrtResetDevice(opt.device);
        return 1;
    }

    // ── 数据构造（固定种子可复现）──
    srand(42);
    const uint64_t nBlocks = opt.pairs / RV_BLK;
    const uint32_t shift = static_cast<uint32_t>(__builtin_ctzll(opt.bs));
    const uint32_t bsMask = static_cast<uint32_t>(opt.bs - 1);
    const uint64_t dstBase = 0x100000;  // int32 安全量级（kernel 词平面 int32 数学口径）
    std::vector<int32_t> tokens(opt.pairs);
    std::vector<int32_t> slots(opt.pairs);
    std::vector<int32_t> hostTbl(opt.rowW);
    std::vector<int32_t> resTbl(opt.rowW);
    std::vector<int64_t> kvAddr(opt.rowW);
    for (uint64_t i = 0; i < opt.rowW; ++i) {
        hostTbl[i] = static_cast<int32_t>(rand() % opt.rowW);
        resTbl[i] = static_cast<int32_t>(rand() % opt.rowW);
        kvAddr[i] = static_cast<int64_t>(i) * 0x1000;  // ≤ 2MB，int32 安全
    }
    std::vector<uint32_t> hitsPerBlock(nBlocks);
    for (uint64_t b = 0; b < nBlocks; ++b) {
        uint32_t hits = 0;
        for (uint32_t j = 0; j < RV_BLK; ++j) {
            const bool hit = (static_cast<uint32_t>(rand() % 1000) < opt.hitRate * 1000.0);
            uint32_t srcLogical;
            if (hit) {
                // seq 模式：块内第 hits 个命中的 srcLogical = hits（收集偏移升序）；
                // random 模式：均匀随机（真实 topk 分布）
                srcLogical = opt.patternSeq ? (hits < opt.rowW ? hits : 0)
                                            : static_cast<uint32_t>(rand() % opt.rowW);
                ++hits;
            } else {
                srcLogical = 0;
            }
            const uint32_t srcOff = static_cast<uint32_t>(rand() % opt.bs);
            const uint32_t dstLogical = static_cast<uint32_t>(rand() % opt.rowW);
            const uint32_t dstOff = static_cast<uint32_t>(rand() % opt.bs);
            tokens[b * RV_BLK + j] = hit ? static_cast<int32_t>((srcLogical << shift) | srcOff) : -1;
            slots[b * RV_BLK + j] = static_cast<int32_t>((dstLogical << shift) | dstOff);
        }
        hitsPerBlock[b] = hits;
    }
    uint64_t totalHits = 0;
    for (uint64_t b = 0; b < nBlocks; ++b) {
        totalHits += hitsPerBlock[b];
    }

    // ── 参照实现（与 kernel 词平面逐字比对；int64 全程口径）──
    std::vector<uint64_t> expect(opt.pairs * RV_WQE_WORDS, 0);
    for (uint64_t b = 0; b < nBlocks; ++b) {
        uint32_t ordinal = 0;
        for (uint32_t j = 0; j < RV_BLK; ++j) {
            if (tokens[b * RV_BLK + j] < 0) {
                continue;
            }
            const int32_t tok = tokens[b * RV_BLK + j];
            const int32_t slt = slots[b * RV_BLK + j];
            const uint32_t srcLogical = static_cast<uint32_t>(tok) >> shift;
            const uint32_t srcOff = static_cast<uint32_t>(tok) & bsMask;
            const uint32_t dstLogical = static_cast<uint32_t>(slt) >> shift;
            const uint32_t dstOff = static_cast<uint32_t>(slt) & bsMask;
            const int32_t srcBlk = hostTbl[srcLogical];
            const int32_t dstBlk = resTbl[dstLogical];
            const uint64_t srcAddr = static_cast<uint64_t>(kvAddr[srcBlk]) +
                                     static_cast<uint64_t>(srcOff) * opt.recBytes;
            const uint64_t dstAddr =
                dstBase + (static_cast<uint64_t>(dstBlk << shift) + dstOff) * opt.recBytes;
            // GM 词平面布局：[block][word][lane]
            uint64_t *plane = &expect[(b * RV_WQE_WORDS) * RV_BLK];
            plane[0 * RV_BLK + ordinal] = ordinal;
            plane[1 * RV_BLK + ordinal] = 0x1111111111111111ULL;
            plane[2 * RV_BLK + ordinal] = 0x2222222222222222ULL;
            plane[3 * RV_BLK + ordinal] = 0x3333333333333333ULL;
            plane[4 * RV_BLK + ordinal] = static_cast<uint64_t>(static_cast<uint32_t>(tok));
            plane[5 * RV_BLK + ordinal] = dstAddr;
            plane[6 * RV_BLK + ordinal] = srcAddr;
            plane[7 * RV_BLK + ordinal] = opt.recBytes;
            ++ordinal;
        }
    }

    // ── GM 分配与上传 ──
    void *tokBuf = nullptr;
    void *slotBuf = nullptr;
    void *tblBuf = nullptr;
    void *kvBuf = nullptr;
    void *wqeBuf = nullptr;
    void *statusBuf = nullptr;
    const size_t tblBytes = opt.rowW * 4;
    int32_t ret = 0;
    ret = api.aclrtMalloc(&tokBuf, opt.pairs * 4, 0);
    ret |= (ret != 0) ? 0 : api.aclrtMalloc(&slotBuf, opt.pairs * 4, 0);
    ret |= (ret != 0) ? 0 : api.aclrtMalloc(&tblBuf, tblBytes * 2, 0);
    ret |= (ret != 0) ? 0 : api.aclrtMalloc(&kvBuf, opt.rowW * 8, 0);
    ret |= (ret != 0) ? 0 : api.aclrtMalloc(&wqeBuf, opt.pairs * RV_WQE_WORDS * 8, 0);
    ret |= (ret != 0) ? 0 : api.aclrtMalloc(&statusBuf, RV_STATUS_WORDS * 8, 0);
    if (ret != 0 || tokBuf == nullptr || slotBuf == nullptr || tblBuf == nullptr || kvBuf == nullptr ||
        wqeBuf == nullptr || statusBuf == nullptr) {
        printf("[rv][ERROR] aclrtMalloc failed\n");
        return 1;
    }
    // hostTbl + resTbl 拼一段上传（kernel 两指针相差 rowW*4）
    std::vector<int32_t> tbl2(tblBytes * 2 / 4);
    memcpy(tbl2.data(), hostTbl.data(), tblBytes);
    memcpy(tbl2.data() + opt.rowW, resTbl.data(), tblBytes);
    (void)api.aclrtMemcpy(tokBuf, opt.pairs * 4, tokens.data(), opt.pairs * 4, 1 /*H2D*/);
    (void)api.aclrtMemcpy(slotBuf, opt.pairs * 4, slots.data(), opt.pairs * 4, 1);
    (void)api.aclrtMemcpy(tblBuf, tblBytes * 2, tbl2.data(), tblBytes * 2, 1);
    (void)api.aclrtMemcpy(kvBuf, opt.rowW * 8, kvAddr.data(), opt.rowW * 8, 1);
    (void)api.aclrtMemset(wqeBuf, opt.pairs * RV_WQE_WORDS * 8, 0, opt.pairs * RV_WQE_WORDS * 8);
    (void)api.aclrtMemset(statusBuf, RV_STATUS_WORDS * 8, 0, RV_STATUS_WORDS * 8);

    void *stream = nullptr;
    (void)api.aclrtCreateStream(&stream);

    // ── 下发（14 参数 + overflow 尾槽 = 15 槽）──
    uint64_t kargs[15] = {0};
    kargs[0] = reinterpret_cast<uint64_t>(tokBuf);
    kargs[1] = reinterpret_cast<uint64_t>(slotBuf);
    kargs[2] = reinterpret_cast<uint64_t>(tblBuf);
    kargs[3] = reinterpret_cast<uint64_t>(tblBuf) + tblBytes;
    kargs[4] = reinterpret_cast<uint64_t>(kvBuf);
    kargs[5] = reinterpret_cast<uint64_t>(wqeBuf);
    kargs[6] = reinterpret_cast<uint64_t>(statusBuf);
    kargs[7] = opt.pairs;
    kargs[8] = shift;
    kargs[9] = opt.recBytes;
    kargs[10] = opt.repeats;
    kargs[11] = opt.patternSeq ? 1 : 0;
    kargs[12] = opt.rowW;
    kargs[13] = dstBase;

    const int32_t lr = RvLaunch(api, func, stream, kargs, sizeof(kargs));
    if (lr != 0) {
        printf("[rv][ERROR] aclrtLaunchKernelWithHostArgs ret=%d\n", lr);
        return 1;
    }
    if (api.aclrtSynchronizeStream(stream) != 0) {
        printf("[rv][ERROR] aclrtSynchronizeStream failed\n");
        return 1;
    }

    // ── 读回与判读 ──
    uint64_t status[RV_STATUS_WORDS] = {0};
    std::vector<uint64_t> got(opt.pairs * RV_WQE_WORDS, 0);
    (void)api.aclrtMemcpy(status, RV_STATUS_WORDS * 8, statusBuf, RV_STATUS_WORDS * 8, 2 /*D2H*/);
    (void)api.aclrtMemcpy(got.data(), opt.pairs * RV_WQE_WORDS * 8, wqeBuf, opt.pairs * RV_WQE_WORDS * 8, 2);

    if (status[15] != RV_STATUS_MAGIC) {
        printf("[rv][ERROR] status magic mismatch: 0x%llx（状态页未被内核写回？）\n",
               (unsigned long long)status[15]);
        return 1;
    }
    if (status[0] != 0) {
        printf("[rv][ERROR] kernel failed: status=0x%llx\n", (unsigned long long)status[0]);
        return 1;
    }

    // 全量词平面校验
    uint64_t badWords = 0;
    for (uint64_t e = 0; e < opt.pairs * RV_WQE_WORDS; ++e) {
        if (got[e] != expect[e]) {
            ++badWords;
            if (badWords <= 8) {
                printf("[rv][ERROR] mismatch idx=%llu got=0x%llx expect=0x%llx\n", (unsigned long long)e,
                       (unsigned long long)got[e], (unsigned long long)expect[e]);
            }
        }
    }
    const bool verifyOk = (badWords == 0);

    // 周期判读（GetSystemCycle ~1GHz：1 cycle ≈ 1ns）
    const double denom = static_cast<double>(opt.repeats) * static_cast<double>(totalHits);
    auto ns = [&](uint64_t cyc) { return denom > 0 ? static_cast<double>(cyc) / denom : 0.0; };
    const double cLoad = ns(status[2]);
    const double cMask = ns(status[3]);
    const double cOff = ns(status[4]);
    const double cG1 = ns(status[5]);
    const double cOff2 = ns(status[6]);
    const double cG2 = ns(status[7]);
    const double cCon = ns(status[8]);
    const double cShip = ns(status[9]);
    const double cSum = cLoad + cMask + cOff + cG1 + cOff2 + cG2 + cCon + cShip;
    const double cLoop = ns(status[10]);

    printf("[rv] config: pairs=%llu blk=%u row-w=%llu bs=%llu hit=%.1f%% pattern=%s rec=%llu repeats=%llu\n",
           (unsigned long long)opt.pairs, RV_BLK, (unsigned long long)opt.rowW, (unsigned long long)opt.bs,
           opt.hitRate * 100.0, opt.patternSeq ? "seq" : "random", (unsigned long long)opt.recBytes,
           (unsigned long long)opt.repeats);
    printf("[rv] hits: total=%llu avg/blk=%.1f (%.1f%%)\n", (unsigned long long)totalHits,
           static_cast<double>(totalHits) / static_cast<double>(nBlocks),
           100.0 * static_cast<double>(totalHits) / static_cast<double>(opt.pairs));
    printf("[rv] phase ns/rec: load=%.2f mask=%.2f off=%.2f g1=%.2f off2=%.2f g2=%.2f constr=%.2f ship=%.2f\n",
           cLoad, cMask, cOff, cG1, cOff2, cG2, cCon, cShip);
    printf("[rv] C(sum)=%.2f ns/rec | C(loop)=%.2f ns/rec\n", cSum, cLoop);
    printf("[rv] verify: %s (%llu words checked)\n", verifyOk ? "PASS" : "FAIL",
           (unsigned long long)(opt.pairs * RV_WQE_WORDS));
    printf("[rv] 口径注记：WQE 词平面出货（8×2KB），SQ 64B/条连续所需转置未计入；\n"
           "       地址 int32 数学（真实 int64 ~2× 操作）；越界校验未向量化——三项均为乐观偏差。\n");
    if (!verifyOk) {
        printf("[rv] VERDICT: FAIL（正确性闸门未过，速率数据作废）\n");
    } else if (cLoop <= RV_TARGET_EXCELLENT_NS) {
        printf("[rv] VERDICT: EXCELLENT（C(loop)=%.2f ≤ %.1f，形态乙计算段 2× 引擎余量）\n", cLoop,
               RV_TARGET_EXCELLENT_NS);
    } else if (cLoop <= RV_TARGET_ENGINE_NS) {
        printf("[rv] VERDICT: PASS（C(loop)=%.2f ≤ %.1f，形态乙计算段 ≥ 引擎速率 38M/s）\n", cLoop,
               RV_TARGET_ENGINE_NS);
    } else {
        printf("[rv] VERDICT: FAIL（C(loop)=%.2f > %.1f，计算段成墙——按设计文档 §六分叉）\n", cLoop,
               RV_TARGET_ENGINE_NS);
    }

    (void)api.aclrtDestroyStream(stream);
    (void)api.aclrtFree(tokBuf);
    (void)api.aclrtFree(slotBuf);
    (void)api.aclrtFree(tblBuf);
    (void)api.aclrtFree(kvBuf);
    (void)api.aclrtFree(wqeBuf);
    (void)api.aclrtFree(statusBuf);
    (void)api.aclrtBinaryUnLoad(binHandle);
    (void)api.aclrtResetDevice(opt.device);
    return verifyOk ? 0 : 1;
}
