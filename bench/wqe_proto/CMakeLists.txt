# ----------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# wqe_proto P1（形态乙最小协议闭环）构建
# 工程路径平移自 aiv_urma_poc（方案 B：ascendc_fatbin_library + 纯 CXX host 显式加载）。
# hcomm 类型头（EndpointDesc/ChannelDesc 等）为本目录 vendored 副本（include/hcomm/，
# 拷贝自 aiv_urma_poc，其 ABI 已在 A5 真机全 PASS 回归），无需外部解析链。
# 前置：source <CANN>/set_env.sh；板型覆盖：WP_SOC_VERSION=ascend950dt_<id> ./build.sh
# 构建：./build.sh（产物 build/poc/wqe_proto + build/poc/wqe_proto_kernel.o）
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
project(wqe_proto LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE RELEASE)
endif()

if(NOT DEFINED ENV{ASCEND_HOME_PATH})
    message(FATAL_ERROR "ASCEND_HOME_PATH not set, please source CANN set_env.sh first")
endif()

if(NOT DEFINED SOC_VERSION)
    set(SOC_VERSION "ascend950pr_9599" CACHE STRING "SoC version for ascendc fatbin build (A5: ascend950pr_<id> / ascend950dt_<id>)")
endif()
message(STATUS "wp: SOC_VERSION = ${SOC_VERSION}")

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    endif()
endif()
message(STATUS "wp: ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

set(ASCENDC_CMAKE "$ENV{ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
if(NOT EXISTS ${ASCENDC_CMAKE})
    message(FATAL_ERROR "${ASCENDC_CMAKE} not found. 确认 CANN(>=9.1) 安装包含 ascendc_kernel_cmake")
endif()
include(${ASCENDC_CMAKE})

# ── E3/E1 内核侧 API 头解析（平移 aiv_urma_poc 同款四路逻辑）──
#   adv_api/hcomm/hcomm.h        → AscendC::Hcomm 设备侧 API（E3 库对照）
#   c_api/vector_datamove/...    → asc_copy_ub2gm_align 等（E1 写穿原语）
#   优先级：ASC_DEVKIT_ROOT 显式指定 → CANN 自带 devkit($ASCEND_HOME_PATH/asc/include)
#           → ~/asc-devkit → ASC_COMM_ROOT 兼容拷贝
set(WP_DEVKIT_INCLUDE_DIR "")
if(ASC_DEVKIT_ROOT AND EXISTS "${ASC_DEVKIT_ROOT}/include/adv_api/hcomm/hcomm.h")
    set(WP_DEVKIT_INCLUDE_DIR "${ASC_DEVKIT_ROOT}/include")
elseif(EXISTS "$ENV{ASCEND_HOME_PATH}/asc/include/adv_api/hcomm/hcomm.h")
    set(WP_DEVKIT_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/asc/include")
    # 捆绑 devkit 的 c_api/defs/type.h 与 version/asc_devkit_version.h 在 $ASCEND_HOME_PATH/include
    if(EXISTS "$ENV{ASCEND_HOME_PATH}/include/version/asc_devkit_version.h")
        list(APPEND WP_DEVKIT_INCLUDE_DIR "$ENV{ASCEND_HOME_PATH}/include")
    endif()
elseif(EXISTS "$ENV{HOME}/asc-devkit/include/adv_api/hcomm/hcomm.h")
    set(WP_DEVKIT_INCLUDE_DIR "$ENV{HOME}/asc-devkit/include")
elseif(ASC_COMM_ROOT AND EXISTS "${ASC_COMM_ROOT}/include/aicore/hcomm/hcomm.h")
    set(WP_DEVKIT_INCLUDE_DIR "${CMAKE_CURRENT_BINARY_DIR}/hcomm_compat/include")
    file(COPY ${ASC_COMM_ROOT}/include/aicore/hcomm/ DESTINATION ${WP_DEVKIT_INCLUDE_DIR}/adv_api/hcomm)
else()
    message(FATAL_ERROR "adv_api/hcomm/hcomm.h not found（E3 库对照需要）。任选其一：
  1) cmake -DASC_DEVKIT_ROOT=<devkit 根>（含 include/adv_api/hcomm/hcomm.h）
  2) 安装自带 devkit 的 CANN（$ASCEND_HOME_PATH/asc/include/adv_api/hcomm/hcomm.h）
  3) ~/asc-devkit/include/adv_api/hcomm/hcomm.h
  4) cmake -DASC_COMM_ROOT=<asc-comm 根>（include/aicore/hcomm → 兼容拷贝）")
endif()
message(STATUS "wp: devkit include = ${WP_DEVKIT_INCLUDE_DIR}")

# ── kernel：独立算子二进制（fatbin，符号原名 wqe_proto）──
ascendc_fatbin_library(wqe_proto_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/wqe_proto_kernel.cpp
)
if(COMMAND ascendc_include_directories)
    ascendc_include_directories(wqe_proto_kernel PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${WP_DEVKIT_INCLUDE_DIR}
    )
else()
    target_include_directories(wqe_proto_kernel PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${WP_DEVKIT_INCLUDE_DIR}
    )
endif()

# ── host：纯 C++，无链接期 CANN 依赖（dlopen/dlsym）──
add_executable(wqe_proto
    host/wqe_proto_main.cpp
    host/wqe_proto_api.cpp
    host/wqe_proto_eid.cpp
    host/wqe_proto_tcp.cpp
)
target_include_directories(wqe_proto PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/host
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_link_libraries(wqe_proto PRIVATE dl pthread)
