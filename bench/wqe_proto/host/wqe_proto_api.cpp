/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto P1 dlsym API 实现（aiv_urma_poc poc_api.cpp 平移）。
 */

#include "wqe_proto_api.h"

#include <dlfcn.h>

static int LoadOneLib(void *&handle, const std::string &path)
{
    handle = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (handle == nullptr) {
        printf("[wp][ERROR] dlopen %s failed: %s\n", path.c_str(), dlerror());
        return -1;
    }
    return 0;
}

#define WP_DLSYM(var, handle, name)                                                                           \
    do {                                                                                                      \
        (var) = reinterpret_cast<decltype(var)>(dlsym((handle), (name)));                                     \
        if ((var) == nullptr) {                                                                               \
            printf("[wp][ERROR] dlsym %s failed: %s\n", (name), dlerror());                                   \
            return -1;                                                                                        \
        }                                                                                                     \
    } while (0)

#define WP_DLSYM_OPT(var, handle, name)                                                                       \
    do {                                                                                                      \
        (var) = reinterpret_cast<decltype(var)>(dlsym((handle), (name)));                                     \
        if ((var) == nullptr) {                                                                               \
            printf("[wp][WARN] dlsym %s not exported, fallback path will be used\n", (name));                 \
        }                                                                                                     \
    } while (0)

int WpLoadApi(WpDynApi &api, const std::string &ascendHome)
{
    void *aclHandle = nullptr;
    if (LoadOneLib(aclHandle, ascendHome + "/lib64/libascendcl.so") != 0) {
        return -1;
    }
    WP_DLSYM(api.aclInit, aclHandle, "aclInit");
    WP_DLSYM(api.aclrtSetDevice, aclHandle, "aclrtSetDevice");
    WP_DLSYM(api.aclrtResetDevice, aclHandle, "aclrtResetDevice");
    WP_DLSYM(api.aclrtMalloc, aclHandle, "aclrtMalloc");
    WP_DLSYM(api.aclrtFree, aclHandle, "aclrtFree");
    WP_DLSYM(api.aclrtMemcpy, aclHandle, "aclrtMemcpy");
    WP_DLSYM(api.aclrtMemset, aclHandle, "aclrtMemset");
    WP_DLSYM(api.aclrtCreateStream, aclHandle, "aclrtCreateStream");
    WP_DLSYM(api.aclrtDestroyStream, aclHandle, "aclrtDestroyStream");
    WP_DLSYM(api.aclrtSynchronizeStream, aclHandle, "aclrtSynchronizeStream");
    WP_DLSYM(api.rtGetDeviceInfo, aclHandle, "rtGetDeviceInfo");
    WP_DLSYM_OPT(api.aclrtGetPhyDevIdByLogicDevId, aclHandle, "aclrtGetPhyDevIdByLogicDevId");
    WP_DLSYM(api.aclrtCreateBinary, aclHandle, "aclrtCreateBinary");
    WP_DLSYM(api.aclrtDestroyBinary, aclHandle, "aclrtDestroyBinary");
    WP_DLSYM(api.aclrtBinaryLoad, aclHandle, "aclrtBinaryLoad");
    WP_DLSYM_OPT(api.aclrtBinaryLoadFromFile, aclHandle, "aclrtBinaryLoadFromFile");
    WP_DLSYM(api.aclrtBinaryUnLoad, aclHandle, "aclrtBinaryUnLoad");
    WP_DLSYM(api.aclrtBinaryGetFunction, aclHandle, "aclrtBinaryGetFunction");
    WP_DLSYM(api.aclrtLaunchKernelWithHostArgs, aclHandle, "aclrtLaunchKernelWithHostArgs");

    void *hcommHandle = nullptr;
    std::string libPath = ascendHome + "/lib64/libhcomm.so";
    if (LoadOneLib(hcommHandle, libPath) != 0) {
        libPath = ascendHome + "/runtime/lib64/hcomm/libhcomm.so";
        if (LoadOneLib(hcommHandle, libPath) != 0) {
            return -1;
        }
    }
    WP_DLSYM(api.HcommEndpointCreate, hcommHandle, "HcommEndpointCreate");
    WP_DLSYM(api.HcommEndpointDestroy, hcommHandle, "HcommEndpointDestroy");
    WP_DLSYM(api.HcommMemReg, hcommHandle, "HcommMemReg");
    WP_DLSYM(api.HcommMemUnreg, hcommHandle, "HcommMemUnreg");
    WP_DLSYM(api.HcommMemExport, hcommHandle, "HcommMemExport");
    WP_DLSYM(api.HcommMemImport, hcommHandle, "HcommMemImport");
    WP_DLSYM(api.HcommMemUnimport, hcommHandle, "HcommMemUnimport");
    WP_DLSYM(api.HcommChannelCreate, hcommHandle, "HcommChannelCreate");
    WP_DLSYM(api.HcommChannelGetStatus, hcommHandle, "HcommChannelGetStatus");
    WP_DLSYM(api.HcommChannelDestroy, hcommHandle, "HcommChannelDestroy");

    printf("[wp] all dynamic symbols loaded (libascendcl + libhcomm)\n");
    return 0;
}
