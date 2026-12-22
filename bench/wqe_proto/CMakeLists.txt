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

# 先定格 CANN 根为普通变量：CANN 的 ascendc.cmake 在 include 过程中会改写
# ENV{ASCEND_HOME_PATH}（include 后 $ENV 展开的 EXISTS 判假），此后只引用 ${CANN_ROOT}
set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")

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

# ── E3/E1 内核侧 API 头（产品内核同款实证目录）──
#   asccomm/asccomm.h          → asc::asccomm_impl AIV 经典 API（E3 库对照）
#   c_api/vector_datamove/...  → asc_copy_ub2gm_align 等（E1 写穿原语）
#   CANN 标准落位（对齐官方 asc-comm scripts/package/build_package.sh 布局）：
#     $ASCEND_HOME_PATH/asc/include/comm_api/aicore/asccomm（公共头）
#     $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/asccomm（impl 树——相对链自解析）
#   注：CANN beta.2 自带 aarch64-linux/asc/include/adv_api/hcomm/hcomm.h 为半套
#   （缺 impl 兄弟树，:478 相对链断）——弃用，直调 asccomm 层。
set(ASCCOMM_INC "${CANN_ROOT}/asc/include/comm_api/aicore")
if(NOT EXISTS "${ASCCOMM_INC}/asccomm/asccomm.h")
    message(FATAL_ERROR "asccomm/asccomm.h not found: ${ASCCOMM_INC}/asccomm/asccomm.h\n"
        "按 CANN 标准布局放置（对齐 asc-comm scripts/package/build_package.sh）：\n"
        "  cp -r <asc-comm>/include/aicore/asccomm $ASCEND_HOME_PATH/asc/include/comm_api/aicore/\n"
        "  cp -r <asc-comm>/src/aicore/asccomm     $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/")
endif()
message(STATUS "wp: ASCOMM_INC = ${ASCCOMM_INC}")

# ── kernel：独立算子二进制（fatbin，符号原名 wqe_proto）──
ascendc_fatbin_library(wqe_proto_kernel
    ${CMAKE_CURRENT_SOURCE_DIR}/kernel/wqe_proto_kernel.cpp
)
if(COMMAND ascendc_include_directories)
    ascendc_include_directories(wqe_proto_kernel PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${ASCCOMM_INC}
        ${CANN_ROOT}/include
    )
else()
    target_include_directories(wqe_proto_kernel PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/common
        ${ASCCOMM_INC}
        ${CANN_ROOT}/include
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
