#!/bin/bash
# wqe_proto P1 构建脚本（A5 环境执行）
# 前置：source CANN set_env.sh（ASCEND_HOME_PATH 生效）
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build/poc"

if [ -z "${ASCEND_HOME_PATH}" ]; then
    echo "[wp][ERROR] ASCEND_HOME_PATH not set, please source CANN set_env.sh first"
    exit 1
fi
echo "[wp] ASCEND_HOME_PATH = ${ASCEND_HOME_PATH}"

SOC_VERSION="${WP_SOC_VERSION:-ascend950pr_9599}"
echo "[wp] SOC_VERSION = ${SOC_VERSION}"

export ASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH}}"

rm -rf "${BUILD_DIR}"

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DSOC_VERSION="${SOC_VERSION}" \
    -DASCEND_CANN_PACKAGE_PATH="${ASCEND_CANN_PACKAGE_PATH}" \
    -DCMAKE_BUILD_TYPE=RELEASE \
    -DCMAKE_INSTALL_PREFIX="${BUILD_DIR}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"
cmake --install "${BUILD_DIR}" > /dev/null

BIN="${BUILD_DIR}/wqe_proto"
if [ ! -f "${BIN}" ]; then
    echo "[wp][ERROR] build output not found: ${BIN}"
    exit 1
fi

FATBIN="${BUILD_DIR}/fatbin/wqe_proto_kernel/wqe_proto_kernel.o"
if [ ! -f "${FATBIN}" ]; then
    FATBIN="$(find "${BUILD_DIR}" -name 'wqe_proto_kernel.o' | head -1)"
fi
if [ -z "${FATBIN}" ] || [ ! -f "${FATBIN}" ]; then
    echo "[wp][ERROR] fatbin output not found under ${BUILD_DIR}"
    exit 1
fi
cp -f "${FATBIN}" "${BUILD_DIR}/wqe_proto_kernel.o"

if command -v readelf >/dev/null 2>&1; then
    UNDEF_COUNT="$(readelf -sW "${BUILD_DIR}/wqe_proto_kernel.o" 2>/dev/null | grep -c ' UNDEF ' || true)"
    echo "[wp] fatbin UNDEF symbol count: ${UNDEF_COUNT}"
    if [ "${UNDEF_COUNT}" != "0" ]; then
        echo "[wp][WARN] fatbin 存在未解析符号，明细："
        readelf -sW "${BUILD_DIR}/wqe_proto_kernel.o" 2>/dev/null | grep ' UNDEF ' | head -20
    fi
fi

echo "[wp] build done:"
echo "  host bin : ${BIN}"
echo "  fatbin   : ${BUILD_DIR}/wqe_proto_kernel.o"
echo ""
echo "[wp] run（两节点，先 server 后 client）："
echo "  server: ${BIN} --role server --device <id>"
echo "  client: ${BIN} --role client --peer-ip <server_ip> --device <id> [--records 32768 --rec-bytes 1152 --batch 256]"
