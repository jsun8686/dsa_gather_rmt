# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
# pybind 扩展打包：dsa_rmt_ext._dsa_rmt（client 建链 + 算子提交）+ dsa_rmt python 包。
# 构建需 pybind11（pip install pybind11 setuptools）。
# include 目录使用绝对路径：pip 构建子进程 CWD 不保证为项目根，相对路径会解析失败。

import os
import platform

from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

ROOT = os.path.dirname(os.path.abspath(__file__))


def _asccomm_host_include_dirs():
    """asc::asccomm host 头（asccomm/asccomm_host.h 及其 hcomm 依赖链）的 include 根
    集合，只认 CANN 标准落位（对齐 asc-comm scripts/package/build_package.sh 布局）。
    返回真实存在的目录列表；asccomm_host.h 缺失时构建期显性报错。"""
    ascend = os.environ.get("ASCEND_HOME_PATH", "")
    if not ascend:
        raise RuntimeError("ASCEND_HOME_PATH not set: source CANN set_env.sh 后重试（ext 编译依赖）")
    arch = platform.machine() or "aarch64"
    cands = [
        os.path.join(ascend, "asc", "include", "comm_api", "aicore"),
        os.path.join(ascend, "asc", "include", "comm_api"),
        os.path.join(ascend, arch + "-linux", "pkg_inc"),
        os.path.join(ascend, arch + "-linux", "include"),
        os.path.join(ascend, arch + "-linux", "include", "hcomm"),
        os.path.join(ascend, "include"),
    ]
    dirs = [d for d in cands if os.path.isdir(d)]
    if not any(os.path.isfile(os.path.join(d, "asccomm", "asccomm_host.h")) for d in dirs):
        raise RuntimeError(
            "asccomm/asccomm_host.h not found (ext 需要 asc::make_multi_channel_handle)："
            "按 CANN 标准布局放置（对齐 asc-comm scripts/package/build_package.sh）：\n"
            "  cp -r <asc-comm>/include/aicore/asccomm $ASCEND_HOME_PATH/asc/include/comm_api/aicore/\n"
            "  cp -r <asc-comm>/src/aicore/asccomm     $ASCEND_HOME_PATH/asc/impl/comm_api/aicore/")
    return dirs


setup(
    name="dsa_rmt",
    version="1.0.0",
    description="DSA remote-memory operators (dsa_gather_rmt / dsa_scatter_rmt, AIV direct-drive URMA)",
    packages=["dsa_rmt", "dsa_rmt_ext"],
    package_dir={
        "dsa_rmt": os.path.join("python", "dsa_rmt"),
        "dsa_rmt_ext": "dsa_rmt_ext",
    },
    ext_modules=[
        Pybind11Extension(
            "dsa_rmt_ext._dsa_rmt",
            sources=[
                os.path.join("ext", "dsa_rmt_ext.cpp"),
                os.path.join("host", "op_launcher.cpp"),
                os.path.join("host", "ops.cpp"),
                os.path.join("common", "eid_resolver.cc"),
            ],
            # 仓库根（common/eid_resolver.h、host/*.h 带前缀）+ asccomm host 头链
            include_dirs=[ROOT] + _asccomm_host_include_dirs(),
            cxx_std=17,
        ),
    ],
    cmdclass={"build_ext": build_ext},
    python_requires=">=3.8",
)
