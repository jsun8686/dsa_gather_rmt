#!/bin/bash
# AIV-Direct 向量解析链微基准构建脚本（A5 环境执行）
# 前置：source CANN set_env.sh（ASCEND_HOME_PATH 生效）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build/poc"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[rv][ERROR] ASCEND_HOME_PATH not set, please source CANN set_env.sh first"
    exit 1
fi
echo "[rv] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

# SOC_VERSION：legacy ascendc_kernel_cmake 路径只认这个 CMake 变量。
# A5 = 950PR/950DT：950PR 默认 ascend950pr_9599；变体用 RV_SOC_VERSION=<值> ./build.sh 覆盖。
# 合法取值清单：grep -n "ascend950_list" \
#   $ASCEND_HOME_PATH/tools/tikcpp/ascendc_kernel_cmake/legacy_modules/host_config.cmake
SOC_VERSION="${RV_SOC_VERSION:-ascend950pr_9599}"
echo "[rv] SOC_VERSION = ${SOC_VERSION}"

export ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH}}"

# 全量清建（bench 体量小，fatbin 增量行为未验证）
rm -rf "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DCMAKE_INSTALL_PREFIX="${BUILD_DIR}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"
cmake --install "${BUILD_DIR}" > /dev/null

BIN="${BUILD_DIR}/resolve_vec"
if [ ! -f "${BIN}" ]; then
    echo "[rv][ERROR] build output not found: ${BIN}"
    exit 1
fi

FATBIN="${BUILD_DIR}/fatbin/resolve_vec_kernel/resolve_vec_kernel.o"
if [ ! -f "${FATBIN}" ]; then
    FATBIN="$(find "${BUILD_DIR}" -name 'resolve_vec_kernel.o' | head -1)"
fi
if [ -z "${FATBIN}" ] || [ ! -f "${FATBIN}" ]; then
    echo "[rv][ERROR] fatbin output not found under ${BUILD_DIR}"
    exit 1
fi
# 拷贝到可执行文件同目录：host 默认加载 <exe_dir>/resolve_vec_kernel.o（--kernel-image 可覆盖）
cp -f "${FATBIN}" "${BUILD_DIR}/resolve_vec_kernel.o"

# fatbin 体检：未解析符号（GatherDataCopy 等 API 可用性会在此现形——若 kernel_operator
# 头缺少声明，编译期即报错，本检查兜底设备库未链接场景）
if command -v readelf >/dev/null 2>&1; then
    UNDEF_COUNT="$(readelf -sW "${BUILD_DIR}/resolve_vec_kernel.o" 2>/dev/null | grep -c ' UNDEF ' || true)"
    echo "[rv] fatbin UNDEF symbol count: ${UNDEF_COUNT}"
    if [ "${UNDEF_COUNT}" != "0" ]; then
        echo "[rv][WARN] fatbin 存在未解析符号，明细："
        readelf -sW "${BUILD_DIR}/resolve_vec_kernel.o" 2>/dev/null | grep ' UNDEF ' | head -20
    fi
fi

echo "[rv] build done:"
echo "  host bin : ${BIN}"
echo "  fatbin   : ${BUILD_DIR}/resolve_vec_kernel.o"
echo ""
echo "[rv] run (判读口径见 common/resolve_vec_common.h)："
echo "  ${BIN} --device 1"
echo "  ${BIN} --device 1 --pattern seq          # 顺序收集控制组（量随机惩罚）"
echo "  ${BIN} --device 1 --hit-rate 1.0         # 最坏载荷（全命中）"
echo "  ${BIN} --device 1 --row-w 1024           # 表行宽扫描"
