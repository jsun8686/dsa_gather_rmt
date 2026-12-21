# ----------------------------------------------------------------------------------------------------------
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
# ----------------------------------------------------------------------------------------------------------
# 顶层构建：pool_server（通用 C++，无 CANN 头依赖，dlsym acl/hcomm）+ AIV 内核
# fatbin（NPU 机，需 CANN 环境）。pybind 扩展（dsa_rmt_ext._dsa_rmt）走 setup.py
# （build.sh 统一入口）。
#
# 构建：
#   server（任意 Linux）：cmake -B build/server -D_TARGET=server && cmake --build build/server
#   内核 fatbin（NPU 机，先 source CANN set_env.sh）：
#       cmake -B build/kernel -D_TARGET=kernel && cmake --build build/kernel
#   SOC_VERSION 默认 ascend950pr_9599（板型确认：npu-smi info -t board -i <id>）
# ----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.16)
project(dsa_gather_rmt LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT DEFINED _TARGET)
    set(_TARGET "all" CACHE STRING "build target: server | kernel | all")
endif()

if(_TARGET STREQUAL "server" OR _TARGET STREQUAL "all")
    add_executable(dsa_pool_server
        server/pool_server.cc
        server/server_link.cpp
        common/eid_resolver.cc
    )
    # include 形如 "common/..." / "server/..."（带前缀）→ 以仓库根为 include 根
    target_include_directories(dsa_pool_server PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_link_libraries(dsa_pool_server PRIVATE dl pthread)
endif()

if(_TARGET STREQUAL "kernel" OR _TARGET STREQUAL "all")
    if(NOT DEFINED ENV{ASCEND_HOME_PATH})
        message(FATAL_ERROR "ASCEND_HOME_PATH not set, please source CANN set_env.sh first (kernel target)")
    endif()
    # 先定格 CANN 根为普通变量：CANN 的 ascendc.cmake 在 include 过程中会改写
    # ENV{ASCEND_HOME_PATH}（include 后 $ENV 展开的 EXISTS 判假），此后只引用 ${CANN_ROOT}
    set(CANN_ROOT "$ENV{ASCEND_HOME_PATH}")
    if(NOT DEFINED SOC_VERSION)
        set(SOC_VERSION "ascend950pr_9599" CACHE STRING "SoC version for ascendc fatbin build")
    endif()
    if(NOT DEFINED ASCEND_CANN_PACKAGE_PATH)
        if(DEFINED ENV{ASCEND_CANN_PACKAGE_PATH})
            set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_CANN_PACKAGE_PATH}")
        else()
            set(ASCEND_CANN_PACKAGE_PATH "${CANN_ROOT}")
        endif()
    endif()
    set(ASCENDC_CMAKE "${CANN_ROOT}/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
    if(NOT EXISTS ${ASCENDC_CMAKE})
        message(FATAL_ERROR "${ASCENDC_CMAKE} not found, check CANN(>=9.2.1) install")
    endif()
    include(${ASCENDC_CMAKE})

    # asccomm 唯一来源：CANN 标准落位（对齐官方 asc-comm scripts/package/build_package.sh 布局）——
    #   $ASCEND_HOME_PATH/asc/include/comm_api/aicore/asccomm（公共头）
    #   $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/asccomm（impl 树）
    # 注意：impl 树须为含通道计数器 write-through 修复的版本（跨内核复用批量句柄时，
    # batch_commit 回写的 sqHead/cqHead 需 cache_write_through 刷出，否则连续内核
    # 会读到陈旧通道状态而静默丢弃 WQE）。
    set(ASCCOMM_INC "${CANN_ROOT}/asc/include/comm_api/aicore")
    if(NOT EXISTS "${ASCCOMM_INC}/asccomm/asccomm.h")
        message(FATAL_ERROR "asccomm/asccomm.h not found: ${ASCCOMM_INC}/asccomm/asccomm.h\n"
            "按 CANN 标准布局放置（对齐 asc-comm scripts/package/build_package.sh）：\n"
            "  cp -r <asc-comm>/include/aicore/asccomm $ASCEND_HOME_PATH/asc/include/comm_api/aicore/\n"
            "  cp -r <asc-comm>/src/aicore/asccomm     $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/")
    endif()

    ascendc_fatbin_library(dsa_rmt_kernel
${CMAKE_CURRENT_SOURCE_DIR}/kernels/dsa_gather_rmt_simt.cpp
${CMAKE_CURRENT_SOURCE_DIR}/kernels/dsa_scatter_rmt_simt.cpp
    )
    if(COMMAND ascendc_include_directories)
        ascendc_include_directories(dsa_rmt_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels
            ${ASCCOMM_INC}
            ${CANN_ROOT}/include
        )
    else()
        target_include_directories(dsa_rmt_kernel PRIVATE
            ${CMAKE_CURRENT_SOURCE_DIR}
            ${CMAKE_CURRENT_SOURCE_DIR}/kernels
            ${ASCCOMM_INC}
            ${CANN_ROOT}/include
        )
    endif()
    # SIMT 内核（__global__ __vector__ 入口 + __simt_vf__）：关闭内核类型自动推断，
    # 以入口属性显式定型（对齐 asc-comm SIMT 样例编译口径）
    target_compile_options(dsa_rmt_kernel PRIVATE
        $<$<COMPILE_LANGUAGE:ASC>:--cce-auto-infer-kernel-type=false>
    )
endif()
