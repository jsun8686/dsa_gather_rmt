# dsa_scatter_rmt — 批量块写（本地 HBM → 远端内存池）

## 1. 功能概述

`dsa_scatter_rmt` 将设备侧源物理块整块写入远端内存池目标块，用于池导出/换出
（eviction）：

- **块表驱动**：拷贝清单由调用方分配器给定（`src_blk_list[i] → dst_blk_list[i]`），
  两侧均为块管理池，与 vLLM PagedAttention 的块式 KV cache 布局一致；
- **整块单 WQE**：每块一条 URMA 单边写（数据面对端零 CPU 参与），记录为
  kv‖rope 拼接的连续字节串（单区布局，整块连续搬运）；
- **SIMT 组批提交**：每核 1024-lane 协作组，各 lane 并行构造 WQE、整组统一
  发布（队列满自动提交-释放-重试）；
- **原生多核**：块区间按核均分，每核独占通信通道，核间零依赖。

## 2. 接口定义

### 2.1 提交（torch 层）

```python
from dsa_rmt import npu_dsa_scatter_rmt_submit

handle = npu_dsa_scatter_rmt_submit(
    src_kv,                     # 设备侧源物理块池（rope 融入）
    src_blk_list, dst_blk_list,  # 拷贝清单（分配器给定）
    rmt_mc_list,                # [n_cores] 通道句柄表
    rmt_mc_index, rmt_kv_addr,  # [P_dst] 目标块段号表 / 远端基址表
)
```

| 参数 | 形状 / dtype | 说明 |
| --- | --- | --- |
| `src_kv` | `[P_src, block_size, 1, kv_dim]` fp16/bf16/int8 | 源 KV 物理块池（连续）；`kv_dim` 为 kv 在前、rope 拼接在后的整条记录元素数 |
| `src_blk_list` | `[N]` int32 | 源物理块表 |
| `dst_blk_list` | `[N]` int32 | 目标物理块表（与 `src_blk_list` 逐位配对） |
| `rmt_mc_list` | `[n_cores]` int64 | 每核通信通道句柄；并行核数由此推导（= 建链 `n_cores`） |
| `rmt_mc_index` | `[P_dst]` int64 | 目标块 → 远端段号 |
| `rmt_kv_addr` | `[P_dst]` int64 | 目标块 → 远端记录区基址（device VA，rope 融入） |

通道句柄表与远端地址表由远端内存会话下发（构造方式见仓库 README）。

返回等待句柄 `DsaRmtOpStatus(status_addr, block_dim)`。

### 2.2 结果校验

```python
torch.npu.synchronize()             # 或 poll/wait 完成后
npu_dsa_scatter_rmt_result(handle)   # 纯读校验：完成位 + 错误码
```

## 3. 寻址模型

记 `kvBlkBytes = block_size * kv_dim * kvElemSize`（整条融合记录 × block）：

```
# 源（设备池，一跳）
src = src_kv 基址 + src_blk_list[i] * kvBlkBytes

# 目标（远端池，一跳；段路由）
dst   = rmt_kv_addr[dst_blk_list[i]]
seg   = rmt_mc_index[dst_blk_list[i]]      # get_handle_ref 的 channel_idx
```

每块单条 WQE 整块搬运。非法表项（`src_blk ≥ P_src` 或 `dst_blk ≥ P_dst` 或
负值）报 `0x1xx`——显式拷贝清单中的非法项为调用方错误，不静默丢写。

## 4. 数据类型与对齐约束

- 记录单 dtype（整条 kv‖rope 记录同 dtype）：fp16 / bf16 / int8；
- 单条记录字节数须 32B 对齐：`kv_dim * kvElemSize % 32 == 0`；
- 全部表张量连续、同 device；`src_blk_list`/`dst_blk_list` 等长 int32；
  `rmt_mc_index`/`rmt_kv_addr` 等长 int64。

## 5. 多核并行模型

- 块区间 `[0, blk_cnt)` 按核均分（尾核 +1），核间零依赖、无通信；
- 每核一条独立通信通道（独立 Jetty/SQ），通道由 `rmt_mc_list` 逐核给定；
  本版为单段拓扑（每核恒一通道，`rmt_mc_index` 保留为段路由表位，多段混批
  为后续项）；
- 并行核数 = `rmt_mc_list` 长度（= 建链时的 `n_cores`）。

## 6. 状态页与错误码

状态槽（`status_addr + core_id * 64`）：

- `word0`：非终态低 32 位为阶段码（`0xE2` 初始化 / `0xE3` 队列 / `0xE4` 提交完成）；
  终态 `(1 << 32) | errCode`；
- `word1`：本核搬运块数（终态后有效）。

| 错误码段 | 含义 | 编码 |
| --- | --- | --- |
| `0x1xx` | 块表项非法 | `[16:24]`=1 源侧 / 2 目标侧，低 8 位块序低位 |
| `0x2xx` | 块 WQE 追加失败 | 低 8 位块序低位，`[16:24]` 通信库返回码 |
| `0x4xx` | batch_commit 失败 | `[16:24]` 通信库返回码 |
| `0x5xx` | drain 失败 | 同上 |

SIMT 组批失败为组一致（无法逐 lane 定位），`0x2xx` 低 8 位归因为该轮
rank0 条目的块序低位。

## 7. 使用示例

完整示例见 `tests/test_dsa_rmt.py`（round-trip 对拍，含块随机放置 `--perm`）。

```python
import torch
from dsa_rmt import npu_dsa_scatter_rmt_submit, npu_dsa_scatter_rmt_result

# 源池与拷贝清单由调用方构造；通道/地址表来自远端内存会话（见 README）
h = npu_dsa_scatter_rmt_submit(
    src_kv, src_blk_list, dst_blk_list,
    rmt_mc_list, rmt_mc_index, rmt_kv_addr)
torch.npu.synchronize()
npu_dsa_scatter_rmt_result(h)
```

配套读回（miss 回源）：[dsa_gather_rmt](dsa_gather_rmt.md)。

## 8. 性能特征

- 单边写：对端数据面零 CPU 参与，写路径只有 client 侧 AIV；
- 整块单 WQE（128KB 量级）：WQE 条数比逐 token 提交少约两个数量级；SIMT
  组批每 128 块一轮统一发布（队列满自动提交-释放-重试），拷贝清单长度无上界
  （chunk 循环吸收），收尾一次 `drain`；
- GM 直读直写：无 UB staging、无额外拷贝。
