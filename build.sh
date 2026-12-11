#!/usr/bin/env bash
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
# 统一构建入口：./build.sh [server|kernel|ext|all]
#   server : 远端内存 peer（任意 Linux，dlsym acl/hcomm，无 CANN 头依赖）
#   kernel : dsa_rmt fatbin（NPU 机，需 source CANN set_env.sh；SOC_VERSION 可环境变量覆盖）
#   ext    : pybind 扩展（dsa_rmt_ext._dsa_rmt + dsa_rmt 包，NPU 机）
#   all    : 三者全部（NPU 机完整环境）
set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-all}"
JOBS="${MF_BUILD_JOBS:-$(nproc)}"

build_server() {
    echo "== build dsa_pool_server =="
    cmake -B build/server -D_TARGET=server -DCMAKE_BUILD_TYPE=Release
    cmake --build build/server -j"${JOBS}"
}

build_kernel() {
    echo "== build dsa_rmt kernel fatbin =="
    if [ -z "${ASCEND_HOME_PATH:-}" ]; then
        echo "ERROR: ASCEND_HOME_PATH not set, source CANN set_env.sh first" >&2
        exit 1
    fi
    cmake -B build/kernel -D_TARGET=kernel -DCMAKE_BUILD_TYPE=Release
    cmake --build build/kernel -j"${JOBS}"
    echo "fatbin: $(find build/kernel -name '*.o' | head -5)"
}

build_ext() {
    echo "== build pybind ext (editable) =="
    pip install -e . --no-build-isolation
}

case "${TARGET}" in
server) build_server ;;
kernel) build_kernel ;;
ext) build_ext ;;
all) build_server; build_ext; build_kernel ;;
*)
    echo "usage: $0 [server|kernel|ext|all]" >&2
    exit 1
    ;;
esac
