# dsa_scatter_rmt — 批量块写（本地 HBM → 远端内存池）

## 1. 功能概述

`dsa_scatter_rmt` 将设备侧源物理块整块写入远端内存池目标块，用于池导出/换出
（eviction），与 [dsa_gather_rmt](dsa_gather_rmt.md) 方向互为镜像（gather：远端
→设备回源；scatter：设备→远端导出）：

- **块表驱动**：拷贝清单由调用方分配器给定（`src_blk_list[i] → dst_blk_list[i]`），
  两侧均为块管理池，与 vLLM PagedAttention 的块式 KV cache 布局一致；
- **整块单 WQE**：每块 kv/rope 双区各一条 URMA 单边写（数据面 server 零 CPU
  参与），无 host 中转、无 UB staging；
- **原生多核**：块区间按核均分，每核独占通信通道，核间零依赖。

## 2. 接口定义

### 2.1 提交（torch 层）

```python
from dsa_rmt import npu_dsa_scatter_rmt_submit

handle = npu_dsa_scatter_rmt_submit(
    src_kv, src_rope,            # 设备侧源物理块池（双池同块索引）
    src_blk_list, dst_blk_list,  # 拷贝清单（分配器给定）
    rmt_mc_list,                 # [n_cores] 通道句柄表（RmtPool.mc_table）
    rmt_mc_index,                # [P_dst] 目标块→段号表
    rmt_kv_addr, rmt_rope_addr,  # [P_dst] 目标块远端基址表
)
```

| 参数 | 形状 / dtype | 说明 |
| --- | --- | --- |
| `src_kv` | `[P_src, block_size, 1, kv_dim]` fp16/bf16/int8 | 源 KV 物理块池（连续） |
| `src_rope` | `[P_src, block_size, 1, rope_dim]` fp16/bf16 | 源 RoPE 物理块池（`P_src`/`block_size` 与 KV 池一致） |
| `src_blk_list` | `[N]` int32 | 源物理块表 |
| `dst_blk_list` | `[N]` int32 | 目标物理块表（与 `src_blk_list` 逐位配对） |
| `rmt_mc_list` | `[n_cores]` int64 | 每核通信通道句柄（`RmtPool.mc_table`）；并行核数由此推导（= 建链 `n_cores`） |
| `rmt_mc_index` | `[P_dst]` int64 | 目标块 → 远端段号 |
| `rmt_kv_addr` / `rmt_rope_addr` | `[P_dst]` int64 | 目标块 → 远端区基址（device VA） |

返回等待句柄 `DsaRmtOpStatus(status_addr, block_dim)`。

### 2.2 结果校验

```python
torch.npu.synchronize()             # 或 poll/wait 完成后
npu_dsa_scatter_rmt_result(handle)   # 纯读校验：完成位 + 错误码
```

### 2.3 会话门面（恒等布局）

`RmtPool` 面向单段恒等布局封装了地址表构造与分片：

```python
pool.bind_layout(block_size=128, kv_dim=512, rope_dim=64)  # [kv 区 P 块][rope 区 P 块]
pool.scatter(src_kv, src_rope, src_blk_list, dst_blk_list=None, wait=True)
```

`dst_blk_list` 缺省与 `src_blk_list` 相同（恒等映射）；单次 launch 块数上限
1024（防御性分片，片间等待）。自定义布局（块散布/多段）直接使用 2.1 原语提交
自备地址表。

## 3. 寻址模型

记 `kvBlkBytes = block_size * kv_dim * kvElemSize`（rope 同构）：

```
# 源（设备池，一跳）
src = src_kv 基址 + src_blk_list[i] * kvBlkBytes

# 目标（远端池，一跳；段路由）
dst   = rmt_kv_addr[dst_blk_list[i]]
seg   = rmt_mc_index[dst_blk_list[i]]      # get_handle_ref 的 channel_idx
```

每块搬运 kv、rope 各一条 WQE（`rope` 区为空时只搬 kv）。非法表项（`src_blk ≥ P_src`
或 `dst_blk ≥ P_dst` 或负值）报 `0x1xx`——显式拷贝清单中的非法项为调用方错误，
不静默丢写。

## 4. 数据类型与对齐约束

- dtype 组合与 [dsa_gather_rmt](dsa_gather_rmt.md) 相同（fp16/fp16、bf16/bf16、
  int8/bf16）；
- 单条记录字节数须 32B 对齐：`kv_dim * kvElemSize % 32 == 0`（rope 同构）；
- 全部表张量连续、同 device；`src_blk_list`/`dst_blk_list` 等长 int32；
  `rmt_mc_index`/`rmt_kv_addr`/`rmt_rope_addr` 等长 int64。

## 5. 多核并行模型

- 块区间 `[0, blk_cnt)` 按核均分（尾核 +1），核间零依赖、无通信；
- 每核一条独立通信通道（独立 Jetty/SQ），目标块所在段由 `rmt_mc_index` 路由；
- 并行核数 = `rmt_mc_list` 长度（= 建链时的 `n_cores`）。

## 6. 状态页与错误码

状态槽（`status_addr + core_id * 64`）：

- `word0`：非终态低 32 位为阶段码（`0xE2` 初始化 / `0xE3` 队列 / `0xE4` 提交完成）；
  终态 `(1 << 32) | errCode`；
- `word1`：本核搬运块数（终态后有效）。

| 错误码段 | 含义 | 编码 |
| --- | --- | --- |
| `0x1xx` | 块表项非法 | `[16:24]`=1 源侧 / 2 目标侧，低 8 位块序低位 |
| `0x2xx` | KV 块 WQE 追加失败 | 低 8 位块序低位，`[16:24]` 通信库返回码 |
| `0x3xx` | RoPE 块 WQE 追加失败 | 同上 |
| `0x4xx` | batch_commit 失败 | `[16:24]` 通信库返回码 |
| `0x5xx` | drain 失败 | 同上 |

## 7. 使用示例

完整示例见 `tests/test_dsa_rmt.py`（scatter → gather round-trip 对拍，含块随机
放置 `--perm`）。骨架：

```python
import torch
from dsa_rmt import RmtPool

# 1) 建会话（与 dsa_pool_server 握手建链 + fatbin 装载）
pool = RmtPool(server_ip, 27000, device_id=1, n_cores=4)
pool.create(hbm_addr, hbm_size, "build/kernel/dsa_rmt_kernel.o")

# 2) 固化恒等块布局 + 块表导出
pool.bind_layout(block_size=128, kv_dim=512, rope_dim=64)
pool.scatter(src_kv, src_rope, src_blk_list, wait=True)

# 3) 销毁
pool.destroy()
```

读回（miss 回源）用 [dsa_gather_rmt](dsa_gather_rmt.md)。

## 8. 性能特征

- 单边写：server 数据面零 CPU 参与，写路径只有 client 侧 AIV；
- 整块单 WQE（kv = 128KB、rope = 16KB 量级）：WQE 条数比逐 token 提交少约
  两个数量级，批量缓冲满 32 WQEBB 一次 `batch_commit`，在途达 512 条自动界护
  `drain`（拷贝清单长度无上界时防 SQ/CQ 溢出），收尾一次 `drain`；
- GM 直读直写：无 UB staging、无额外拷贝。
