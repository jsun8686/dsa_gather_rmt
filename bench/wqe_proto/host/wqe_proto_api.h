/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto P1 dlsym API（aiv_urma_poc poc_api 平移：libascendcl + libhcomm 全动态加载，
 * fatbin 显式加载 + AIV 下发类型定义）。
 */

#ifndef WQE_PROTO_API_H
#define WQE_PROTO_API_H

#include <cstdint>
#include <cstdio>
#include <string>

#include "hcomm/hcomm_res.h"

// ── 显式 kernel 下发类型（取值复刻 CANN 开源 acl_rt.h）──
constexpr int32_t WP_LAUNCH_ATTR_SCHEM_MODE = 1;
constexpr int32_t WP_LAUNCH_ATTR_ENGINE_TYPE = 3;
constexpr int32_t WP_LAUNCH_ATTR_TIMEOUT_US = 8;
constexpr int32_t WP_BINARY_LOAD_OPT_LAZY_LOAD = 1;
constexpr int32_t WP_ENGINE_TYPE_AIV = 1;

union WpBinaryLoadOptionValue {
    uint32_t isLazyLoad;
    uint32_t magic;
    int32_t cpuKernelMode;
    uint32_t rsv[4];
};
struct WpBinaryLoadOption {
    int32_t type;
    WpBinaryLoadOptionValue value;
};
struct WpBinaryLoadOptions {
    WpBinaryLoadOption *options;
    size_t numOpt;
};
struct WpTimeoutUs {
    uint32_t timeoutLow;
    uint32_t timeoutHigh;
};
union WpLaunchKernelAttrValue {
    uint8_t schemMode;
    int32_t engineType;
    WpTimeoutUs timeoutUs;
    uint32_t rsv[4];
};
struct WpLaunchKernelAttr {
    int32_t id;
    WpLaunchKernelAttrValue value;
};
struct WpLaunchKernelCfg {
    WpLaunchKernelAttr *attrs;
    size_t numAttrs;
};

struct WpDynApi {
    // libascendcl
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
    int32_t (*rtGetDeviceInfo)(uint32_t, int32_t, int32_t, int64_t *);
    int32_t (*aclrtGetPhyDevIdByLogicDevId)(int32_t, int32_t *);
    // fatbin 显式加载 + AIV 下发
    void *(*aclrtCreateBinary)(const void *, size_t);
    int32_t (*aclrtDestroyBinary)(void *);
    int32_t (*aclrtBinaryLoad)(const void *, void **);
    int32_t (*aclrtBinaryLoadFromFile)(const char *, WpBinaryLoadOptions *, void **);
    int32_t (*aclrtBinaryUnLoad)(void *);
    int32_t (*aclrtBinaryGetFunction)(const void *, const char *, void **);
    int32_t (*aclrtLaunchKernelWithHostArgs)(void *, uint32_t, void *, WpLaunchKernelCfg *, void *, size_t, void *,
                                              size_t);
    // libhcomm
    HcommResult (*HcommEndpointCreate)(const EndpointDesc *, EndpointHandle *);
    HcommResult (*HcommEndpointDestroy)(EndpointHandle);
    HcommResult (*HcommMemReg)(EndpointHandle, const char *, const CommMem *, HcommMemHandle *);
    HcommResult (*HcommMemUnreg)(EndpointHandle, HcommMemHandle);
    HcommResult (*HcommMemExport)(EndpointHandle, HcommMemHandle, void **, uint32_t *);
    HcommResult (*HcommMemImport)(EndpointHandle, const void *, uint32_t, CommMem *);
    HcommResult (*HcommMemUnimport)(EndpointHandle, const void *, uint32_t);
    HcommResult (*HcommChannelCreate)(EndpointHandle, CommEngine, HcommChannelDesc *, uint32_t, ChannelHandle *);
    HcommResult (*HcommChannelGetStatus)(const ChannelHandle *, uint32_t, int32_t *);
    HcommResult (*HcommChannelDestroy)(const ChannelHandle *, uint32_t);
};

int WpLoadApi(WpDynApi &api, const std::string &ascendHome);

#endif  // WQE_PROTO_API_H
