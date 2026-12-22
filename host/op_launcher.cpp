/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 算子启动器实现：aclrt dlsym + aclrtBinaryLoadFromFile +
 * aclrtLaunchKernelWithHostArgs。本文件不依赖 pybind（GIL 由 ext 绑定层管理）。
 */

#include "op_launcher.h"

#include <dlfcn.h>
#include <unistd.h>

#include <cstring>
#include <stdexcept>

namespace dsa_rmt {

namespace {

// aclrt 常量（对齐 CANN acl_rt.h；不在非 CANN 环境引官方头）
constexpr int32_t LAUNCH_ATTR_SCHEM_MODE = 1;
constexpr int32_t LAUNCH_ATTR_ENGINE_TYPE = 3;
constexpr int32_t LAUNCH_ATTR_TIMEOUT_US = 8;
constexpr int32_t BINARY_LOAD_OPT_LAZY_LOAD = 1;
constexpr int32_t ENGINE_TYPE_AIV = 1;

union BinOptVal {
    uint32_t isLazyLoad;
    uint32_t rsv[4];
};
struct BinOpt {
    int32_t type;
    BinOptVal value;
};
struct BinOpts {
    BinOpt *options;
    size_t numOpt;
};
union LaunchAttrVal {
    uint8_t schemMode;
    int32_t engineType;
    struct {
        uint32_t lo, hi;
    } timeoutUs;
    uint32_t rsv[4];
};
struct LaunchAttr {
    int32_t id;
    LaunchAttrVal value;
};
struct LaunchCfg {
    LaunchAttr *attrs;
    size_t numAttrs;
};

struct RtApi {
    int32_t (*aclrtSetDevice)(int32_t);
    int32_t (*aclrtMalloc)(void **, size_t, int32_t);
    int32_t (*aclrtFree)(void *);
    int32_t (*aclrtMemset)(void *, size_t, int32_t, size_t);
    int32_t (*aclrtMemcpy)(void *, size_t, const void *, size_t, int32_t);
    int32_t (*aclrtBinaryLoadFromFile)(const char *, BinOpts *, void **);
    int32_t (*aclrtBinaryUnLoad)(void *);
    int32_t (*aclrtBinaryGetFunction)(const void *, const char *, void **);
    int32_t (*aclrtLaunchKernelWithHostArgs)(void *, uint32_t, void *, LaunchCfg *, void *, size_t, void *, size_t);
};

RtApi rt{};
void *rtLib = nullptr;
void *binary = nullptr;
void *fnGather = nullptr;
void *fnScatter = nullptr;
void *overflowBuf = nullptr;  // 尾槽指向的 8B device buffer（内核不解引用，仅 ABI 配套）
bool inited = false;
int deviceId = -1;
std::string fatbinPath;

template <typename T>
T Sym(const char *name)
{
    auto fn = reinterpret_cast<T>(dlsym(rtLib, name));
    if (fn == nullptr) {
        throw std::runtime_error(std::string("dlsym ") + name + " failed: " + dlerror());
    }
    return fn;
}

void *KernelFn(KernelId id)
{
    switch (id) {
        case KernelId::GATHER:
            return fnGather;
        case KernelId::SCATTER:
            return fnScatter;
    }
    throw std::runtime_error("unknown kernel id");
}

}  // namespace

void LauncherInit(int dev, const std::string &fatbin, const std::string &rtLibPath)
{
    if (inited) {
        if (dev == deviceId && fatbin == fatbinPath) {
            return;  // 幂等复用（同 device + 同 fatbin）
        }
        throw std::runtime_error("launcher already inited with device=" + std::to_string(deviceId) +
                                 " fatbin=" + fatbinPath + ", refusing re-init with device=" + std::to_string(dev) +
                                 " fatbin=" + fatbin);
    }
    rtLib = dlopen(rtLibPath.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (rtLib == nullptr) {
        throw std::runtime_error(std::string("dlopen rt failed: ") + dlerror());
    }
    rt.aclrtSetDevice = Sym<decltype(rt.aclrtSetDevice)>("aclrtSetDevice");
    rt.aclrtMalloc = Sym<decltype(rt.aclrtMalloc)>("aclrtMalloc");
    rt.aclrtFree = Sym<decltype(rt.aclrtFree)>("aclrtFree");
    rt.aclrtMemset = Sym<decltype(rt.aclrtMemset)>("aclrtMemset");
    rt.aclrtMemcpy = Sym<decltype(rt.aclrtMemcpy)>("aclrtMemcpy");
    rt.aclrtBinaryLoadFromFile = Sym<decltype(rt.aclrtBinaryLoadFromFile)>("aclrtBinaryLoadFromFile");
    rt.aclrtBinaryUnLoad = Sym<decltype(rt.aclrtBinaryUnLoad)>("aclrtBinaryUnLoad");
    rt.aclrtBinaryGetFunction = Sym<decltype(rt.aclrtBinaryGetFunction)>("aclrtBinaryGetFunction");
    rt.aclrtLaunchKernelWithHostArgs =
        Sym<decltype(rt.aclrtLaunchKernelWithHostArgs)>("aclrtLaunchKernelWithHostArgs");

    if (rt.aclrtSetDevice(dev) != 0) {
        throw std::runtime_error("aclrtSetDevice failed, deviceId=" + std::to_string(dev));
    }
    if (rt.aclrtMalloc(&overflowBuf, 8, 0) != 0 || overflowBuf == nullptr) {
        throw std::runtime_error("alloc overflow buf failed");
    }
    if (rt.aclrtMemset(overflowBuf, 8, 0, 8) != 0) {
        throw std::runtime_error("memset overflow buf failed");
    }

    BinOpt opt{};
    opt.type = BINARY_LOAD_OPT_LAZY_LOAD;
    opt.value.isLazyLoad = 1;
    BinOpts opts{&opt, 1};
    int32_t ret = rt.aclrtBinaryLoadFromFile(fatbin.c_str(), &opts, &binary);
    if (ret != 0 || binary == nullptr) {
        throw std::runtime_error("BinaryLoadFromFile ret=" + std::to_string(ret) + " path=" + fatbin);
    }
    const char *names[2] = {"dsa_gather_rmt", "dsa_scatter_rmt"};
    void **fns[2] = {&fnGather, &fnScatter};
    for (int i = 0; i < 2; i++) {
        ret = rt.aclrtBinaryGetFunction(binary, names[i], fns[i]);
        if (ret != 0 || *fns[i] == nullptr) {
            throw std::runtime_error(std::string("GetFunction ") + names[i] + " ret=" + std::to_string(ret));
        }
    }
    inited = true;
    deviceId = dev;
    fatbinPath = fatbin;
}

void LauncherClose()
{
    if (binary != nullptr) {
        (void)rt.aclrtBinaryUnLoad(binary);
        binary = nullptr;
    }
    if (overflowBuf != nullptr) {
        (void)rt.aclrtFree(overflowBuf);
        overflowBuf = nullptr;
    }
    fnGather = nullptr;
    fnScatter = nullptr;
    inited = false;
}

uint64_t AllocStatus(uint32_t count)
{
    if (!inited) {
        throw std::runtime_error("launcher not inited");
    }
    if (count == 0) {
        throw std::runtime_error("alloc_status count must be positive");
    }
    void *buf = nullptr;
    const size_t bytes = static_cast<size_t>(count) * 64;
    if (rt.aclrtMalloc(&buf, bytes, 0) != 0 || buf == nullptr) {
        throw std::runtime_error("alloc status failed, count=" + std::to_string(count));
    }
    if (rt.aclrtMemset(buf, bytes, 0, bytes) != 0) {
        throw std::runtime_error("alloc_status memset failed, addr=" +
                                 std::to_string(reinterpret_cast<uint64_t>(buf)) + " bytes=" + std::to_string(bytes));
    }
    return reinterpret_cast<uint64_t>(buf);
}

uint64_t AllocWorkspace(size_t bytes)
{
    if (!inited) {
        throw std::runtime_error("launcher not inited");
    }
    if (bytes == 0) {
        throw std::runtime_error("alloc_workspace bytes must be positive");
    }
    void *buf = nullptr;
    if (rt.aclrtMalloc(&buf, bytes, 0) != 0 || buf == nullptr) {
        throw std::runtime_error("alloc_workspace failed, bytes=" + std::to_string(bytes));
    }
    if (rt.aclrtMemset(buf, bytes, 0, bytes) != 0) {
        throw std::runtime_error("alloc_workspace memset failed, bytes=" + std::to_string(bytes));
    }
    return reinterpret_cast<uint64_t>(buf);
}

void ClearStatus(uint64_t statusAddr, uint32_t slots)
{
    if (!inited) {
        throw std::runtime_error("launcher not inited");
    }
    if (slots == 0) {
        return;
    }
    const size_t bytes = static_cast<size_t>(slots) * 64;
    if (rt.aclrtMemset(reinterpret_cast<void *>(statusAddr), bytes, 0, bytes) != 0) {
        throw std::runtime_error("clear_status memset failed, addr=" + std::to_string(statusAddr) +
                                 " slots=" + std::to_string(slots));
    }
}

int64_t PollStatus(uint64_t statusAddr, int64_t timeoutUs)
{
    if (!inited) {
        throw std::runtime_error("launcher not inited");
    }
    const uint64_t deadline = static_cast<uint64_t>(timeoutUs < 0 ? INT64_MAX : timeoutUs);
    uint64_t waited = 0;
    while (true) {
        uint64_t val = 0;
        if (rt.aclrtMemcpy(&val, 8, reinterpret_cast<const void *>(statusAddr), 8, 3 /*D2H*/) != 0) {
            return -0x1000;  // memcpy 失败
        }
        if ((val >> 32) == 1) {
            return static_cast<int64_t>(val & 0xFFFFFFFF);
        }
        if (waited >= deadline) {
            return -0x2000;  // 超时
        }
        usleep(100);
        waited += 100;
    }
}

uint64_t PeekStatus(uint64_t statusAddr)
{
    if (!inited) {
        throw std::runtime_error("launcher not inited");
    }
    uint64_t v = 0;
    if (rt.aclrtMemcpy(&v, 8, reinterpret_cast<const void *>(statusAddr), 8, 3 /*D2H*/) != 0) {
        return 0xFFFFFFFFFFFFFFFFULL;
    }
    return v;
}

void CopyH2D(uint64_t dst, const void *src, size_t bytes)
{
    if (!inited) {
        throw std::runtime_error("launcher not inited");
    }
    if (bytes == 0) {
        return;
    }
    if (rt.aclrtMemcpy(reinterpret_cast<void *>(dst), bytes, src, bytes, 1 /*H2D*/) != 0) {
        throw std::runtime_error("copy h2d failed, dst=" + std::to_string(dst) +
                                 " bytes=" + std::to_string(bytes));
    }
}

void LaunchKernel(KernelId id, const void *argsStruct, size_t argsSize, uint32_t blockDim, uint64_t stream)
{
    if (!inited) {
        throw std::runtime_error("launcher not inited");
    }
    uint8_t buf[512];
    // 尾槽（工具链为 kernel 恒追加的 8B device buffer 地址参数）按 8B 对齐放置：
    // 结构体 sizeof 非 8 倍数时直接接在末尾会放到非对齐偏移，内核按对齐 ABI 读到垃圾
    const size_t alignedSize = (argsSize + 7U) & ~static_cast<size_t>(7U);
    if (alignedSize + 8 > sizeof(buf)) {
        throw std::runtime_error("args too large");
    }
    memcpy(buf, argsStruct, argsSize);
    if (alignedSize > argsSize) {
        memset(buf + argsSize, 0, alignedSize - argsSize);
    }
    memcpy(buf + alignedSize, &overflowBuf, 8);

    LaunchAttr attrs[3]{};
    attrs[0].id = LAUNCH_ATTR_SCHEM_MODE;
    attrs[0].value.schemMode = 1;
    attrs[1].id = LAUNCH_ATTR_TIMEOUT_US;
    attrs[1].value.timeoutUs = {60 * 1000 * 1000, 0};
    attrs[2].id = LAUNCH_ATTR_ENGINE_TYPE;
    attrs[2].value.engineType = ENGINE_TYPE_AIV;
    LaunchCfg cfg{attrs, 3};

    int32_t ret = rt.aclrtLaunchKernelWithHostArgs(KernelFn(id), blockDim, reinterpret_cast<void *>(stream), &cfg,
                                                   buf, alignedSize + 8, nullptr, 0);
    if (ret != 0) {
        throw std::runtime_error("LaunchKernelWithHostArgs ret=" + std::to_string(ret));
    }
}

}  // namespace dsa_rmt
