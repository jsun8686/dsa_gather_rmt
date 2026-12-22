# ----------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# AIV-Direct 向量解析链微基准（resolve_vec）构建
# 工程路径平移自 aiv_urma_poc（方案 B：ascendc_fatbin_library + 纯 CXX host 显式加载），
# 去除 hcomm 依赖（本 bench 为纯计算链，无通信面）。
# 前置：source <CANN>/set_env.sh（ASCEND_HOME_PATH 生效）
# 板型：SOC_VERSION 默认 ascend950pr_9599（A5 = Ascend 950PR），
#       变体覆盖：RV_SOC_VERSION=ascend950dt_<id> ./build.sh
# 构建：./build.sh（产物 build/poc/resolve_vec + build/poc/resolve_vec_kernel.o）
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
project(resolve_vec LANGUAGES CXX)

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
message(STATUS "rv: SOC_VERSION = ${SOC_VERSION}")

if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
    if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
    else()
        set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}")
    endif()
endif()
message(STATUS "rv: ASCEND_CANN_PACKAGE_PATH = ${ASCEND_CANN_PACKAGE_PATH}")

set(ASCENDC_CMAKE "$ENV{ASCEND_HOME_PATH}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
if(NOT EXISTS ${ASCENDC_CMAKE})
    message(FATAL_ERROR "${ASCENDC_CMAKE} not found. 确认 CANN(>=9.1) 安装包含 ascendc_kernel_cmake")
endif()
include(${ASCENDC_CMAKE})

# ── kernel：独立算子二进制（fatbin，符号原名 resolve_vec）──
ascendc_fatbin_library(resolve_vec_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/resolve_vec_kernel.cpp
)
if(COMMAND ascendc_include_directories)
    ascendc_include_directories(resolve_vec_kernel PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common
    )
else()
    target_include_directories(resolve_vec_kernel PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common
    )
endif()

# ── host：纯 C++，无链接期 CANN 依赖（全部 dlopen/dlsym）──
add_executable(resolve_vec
    host/resolve_vec_main.cpp
)
target_include_directories(resolve_vec PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/common
)
target_link_libraries(resolve_vec PRIVATE dl pthread)
