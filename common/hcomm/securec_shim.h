/*
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * Licensed under CANN Open Software License Agreement Version 2.0 (the "License").
 * <securec.h> 的最小替代实现：使 hcomm API 头在无完整 CANN securec 环境下可编译。
 * 仅 memset_s 为 hcomm_res_defs.h 的内联初始化函数所需。
 */
#ifndef DSA_RMT_SECUREC_SHIM_H
#define DSA_RMT_SECUREC_SHIM_H

#include <cstddef>
#include <cstring>

#ifndef EOK
#define EOK 0
#endif

// errno_t（Linux 下为 int）：securec.h 原生提供，hcomm_res_defs.h 的 ThreadConfigInit 使用
#ifndef DSA_RMT_HAVE_ERRNO_T
#define DSA_RMT_HAVE_ERRNO_T
typedef int errno_t;
#endif

// 带边界检查的 memset 替代：hcomm_res_defs.h 的内联初始化函数使用
inline int dsa_rmt_memset_s(void *dest, size_t destMax, int value, size_t count)
{
    if (dest == nullptr || count > destMax) {
        return -1;
    }
    (void)memset(dest, value, count);
    return EOK;
}

#define memset_s dsa_rmt_memset_s

#endif  // DSA_RMT_SECUREC_SHIM_H
