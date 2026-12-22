/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * 算子启动器：aclrt 显式 dlsym 链 + fatbin 显式加载 + HostArgs launch（8B 对齐
 * 补零 + 8B 尾槽）+ 状态页池。launch 不在内部同步/读 device 内存（图捕获安全）。
 */

#ifndef DSA_RMT_OP_LAUNCHER_H
#define DSA_RMT_OP_LAUNCHER_H

#include <cstdint>
#include <string>

namespace dsa_rmt {

enum class KernelId : uint32_t {
    GATHER = 0,
    SCATTER = 1,
};

// fatbin 显式加载链初始化（同进程幂等：同 device+同 fatbin 复用；不一致显性报错）
void LauncherInit(int deviceId, const std::string &fatbinPath, const std::string &rtLibPath);

void LauncherClose();

// 状态页池：count 槽 × 64B，零初始化；返回 device 地址
uint64_t AllocStatus(uint32_t count);

// 通用 device 缓冲分配（零初始化）：gather 解析工作区等（图外一次分配，地址终身固定）
uint64_t AllocWorkspace(size_t bytes);

// 状态区清零（slots 槽 × 64B）——scatter 提交前调用（launch 前清陈旧 doneSeq；
// gather 不清：图捕获安全语义，槽生命周期由 python 池 + 内核 StatusInit 重置保证）
void ClearStatus(uint64_t statusAddr, uint32_t slots);

// 单槽轮询（阻塞）：终态返回低 32 位 errCode；
// 负哨兵 -0x1000=memcpy 失败 / -0x2000=超时（与内核 errCode 分开报）
int64_t PollStatus(uint64_t statusAddr, int64_t timeoutUs);

// 读回状态槽当前值（result 校验/诊断用；memcpy 失败返回全 1）
uint64_t PeekStatus(uint64_t statusAddr);

// host→device 同步小拷贝（gather ctx 预置等；同步语义保证数据先于后续 launch 就位）
void CopyH2D(uint64_t dst, const void *src, size_t bytes);

// HostArgs launch：args = 参数结构体（调用方保证与内核签名布局一致），
// 内部做 8B 对齐补零 + 尾槽追加 + AIV 引擎属性
void LaunchKernel(KernelId id, const void *args, size_t argsSize, uint32_t blockDim, uint64_t stream);

}  // namespace dsa_rmt

#endif  // DSA_RMT_OP_LAUNCHER_H
