# dsa_gather_rmt — DSA miss 记录回源（远端池批量读）

## 1. 功能概述

`dsa_gather_rmt` 将 DSA（Decode-Sparse-Attention）重计算中未命中 resident 池的
token 记录，从远端内存池批量搬回本端：

- **per-token 粒度、表驱动**：源地址由两级页表（池行 → 源物理块）解析，目标地址由
  resident 页表一跳解析；
- **单记录单 WQE**：每条记录为 kv‖rope 拼接的连续字节串（单区布局），一条
  URMA 单边读整条搬运；
- **URMA 单边读**：AIV 直驱远端内存（数据面对端零 CPU 参与），GM 直写本端
  物理块池，无 host 中转、无 UB staging；
- **SIMT 轮次提交（边界 CQE）**：每核 1024-lane 协作组，各 lane 每轮恰一条
  read_nbi、整轮一次组批发布；组内仅末 lane 的 WQE 生成 CQE（fork
  asccomm_src 的边界 CQE 模式——完成面 CQE 计数 = 轮数，每 WQE 完成消费税
  摊薄 1024×，有序完成保证边界 CQE 落地即前序全完成）；在途达界护（聚合
  预算 ~4096 WQE 按核分摊、下限 1 轮——多核时防聚合未决事务击穿 fabric/远端
  容量）由 rank0 单 lane drain；解析工作区（GM，python 按 pair 数动态定容）由
  python 层池化分配，调用方无感知；
- **逐记录搬运开关**：`miss_mask` 为唯一闸门，命中/非法记录零搬运；
- **原生多核**：记录对（pair）按核均分，每核独占通信通道，核间零依赖。

语义与 vllm-ascend 的 `dsa_gather` 算子族保持一致（miss_mask 闸门、pool_entry
两跳源寻址、三层合法性校验），寻址对象由本地 HBM 池改为远端内存池。

## 2. 接口定义

### 2.1 提交（torch 层）

```python
from dsa_rmt import npu_dsa_gather_rmt_submit

handle = npu_dsa_gather_rmt_submit(
    resident_kv,                                  # 目标物理块池（原地写，rope 融入）
    resident_block_table, host_block_table,      # 两级页表
    request_pool_indices, topk_token_positions,
    resident_slots, miss_mask,                   # 记录面
    block_size, num_requests,                    # 结构参数
    rmt_mc_list, rmt_mc_index, rmt_kv_addr,      # 通道/路由/远端基址表
)
```

| 参数 | 形状 / dtype | 说明 |
| --- | --- | --- |
| `resident_kv` | `[P_dst, block_size, 1, kv_dim]` fp16/bf16/int8 | 目标 KV 物理块池（连续、与本算子其余张量同 device）；`kv_dim` 为 kv 在前、rope 拼接在后的整条记录元素数 |
| `resident_block_table` | `[num_requests, W_dst]` int32 | batch 行 → 目标物理块（resident 页表） |
| `host_block_table` | `[host_pool_capacity, W_src]` int32 | 池行 → 源物理块（远端页表） |
| `request_pool_indices` | `[num_requests]` int32 | batch 行 → 稳定池行（两跳桥） |
| `topk_token_positions` | `[num_requests, query_count]` int32 | 源 token 位置 |
| `resident_slots` | `[num_requests, query_count]` int32 | 目标 slot |
| `miss_mask` | `[num_requests, query_count]` int32 | 搬运开关（非 0 才搬运） |
| `block_size` | int | 物理 block 的 token 数（`>0`，2 的幂） |
| `num_requests` | int | batch 行数（`>0`，须与表 dim0 一致） |
| `rmt_mc_list` | `[n_cores]` int64 | 每核通信通道句柄；并行核数由此推导（= 建链 `n_cores`） |
| `rmt_mc_index` | `[P_src]` int64 | 源物理块 → 远端段号 |
| `rmt_kv_addr` | `[P_src]` int64 | 源物理块 → 远端记录区基址（device VA，rope 融入） |

通道句柄表与远端地址表由远端内存会话下发（构造方式见仓库 README）。

返回等待句柄 `DsaRmtOpStatus(status_addr, block_dim)`。

### 2.2 结果校验

```python
torch.npu.synchronize()          # 调用方保证流完成
npu_dsa_gather_rmt_result(handle)  # 纯读校验：完成位 + 错误码，异常即 RuntimeError
```

`submit` 为纯提交（无 host 阻塞、无 device malloc），可在 NPUGraph 捕获区间内调用；
`result` 为纯读，在图外（回放 + synchronize 之后）调用。

## 3. 寻址模型

记 `pair = r * query_count + q`（batch 行 `r`，槽位 `q`），
`kvRecBytes = kv_dim * kvElemSize`（整条融合记录）：

```
poolEntry = request_pool_indices[r]
token     = topk_token_positions[pair]
slot      = resident_slots[pair]

# 源（两跳）：batch 行 → 稳定池行 → 源物理块
srcBlk    = host_block_table[poolEntry][token / block_size]
srcAddr   = rmt_kv_addr[srcBlk] + (token % block_size) * kvRecBytes

# 目标（一跳）：batch 行 → 目标物理块
dstBlk    = resident_block_table[r][slot / block_size]
dstAddr   = resident_kv 基址 + (dstBlk * block_size + slot % block_size) * kvRecBytes
```

内核按 pair 逐条发起单边读（单记录单 WQE，`kvRecBytes` 整条搬运）。

### 合法性与搬运开关

三层校验全部在 AIV 上完成，任一不过即该 pair **零搬运、不报错**：

1. 索引非负：`poolEntry/token/slot ≥ 0`，`poolEntry < host_pool_capacity`；
2. 逻辑块不越表宽：`token/block_size < W_src`、`slot/block_size < W_dst`；
3. 物理块不越池：`srcBlk < P_src`、`dstBlk < P_dst`（页表项为负同样拒绝）。

`miss_mask[pair] == 0`（命中 resident 或 padding）时该 pair 直接跳过——这是唯一闸门，
算子不感知命中语义本身。

## 4. 数据类型与对齐约束

- 记录单 dtype（整条 kv‖rope 记录同 dtype）：fp16 / bf16 / int8；
- 单条记录字节数须 32B 对齐：`kv_dim * kvElemSize % 32 == 0`，否则提交层直接拒绝
  （URMA WQE 对齐要求）；
- `block_size` 须为 2 的幂（内核移位寻址）；
- 全部表张量 int32、地址/通道表 int64，均须连续（contiguous）；
- 所有张量同一 device；并行核数由 `rmt_mc_list` 长度决定（= 建链 `n_cores`，
  通道句柄逐核各一）。

## 5. 多核并行模型

- 任务单元为 pair，`pairCount = num_requests * query_count`；
- pair 区间按核均分（尾核 +1），核间零依赖、无通信，天然多核（单核句柄
  即单核）；
- 每核一条独立通信通道（独立 Jetty/SQ，提交物理隔离），通道由
  `rmt_mc_list` 逐核给定；本版为单段拓扑（每核恒一通道，`rmt_mc_index`
  保留为段路由表位，多段混批为后续项）；
- 状态页每核独占 64B 槽，`result` 逐核校验。

## 6. 状态页与错误码

状态槽（`status_addr + core_id * 64`）：

- `word0`：非终态低 32 位为阶段码（`0xE2` 初始化 / `0xE3` 队列 / `0xE4` 提交完成，
  用于超时定位）；终态 `(1 << 32) | errCode`；
- `word1`：本核搬运 record 数（终态后有效）。

| 错误码段 | 含义 | 编码 |
| --- | --- | --- |
| `0x2xx` | 记录 WQE 追加失败 | 低 8 位 pair 低位，`[16:24]` 通信库返回码 |
| `0x4xx` | batch_commit 失败 | `[16:24]` 通信库返回码 |
| `0x5xx` | drain 失败 | 同上 |

SIMT 组批失败为组一致（无法逐 lane 定位），`0x2xx` 低 8 位归因为该轮
rank0 条目的 pair 低位。

## 7. 使用示例

完整示例见 `tests/test_dsa_rmt.py`（round-trip 一致性 + golden 对拍）。

```python
import torch
from dsa_rmt import npu_dsa_gather_rmt_submit, npu_dsa_gather_rmt_result

# 页表/记录面由调用方构造；通道/地址表来自远端内存会话（见 README）
h = npu_dsa_gather_rmt_submit(
    resident_kv, res_blk_table, host_blk_table,
    pool_indices, topk, slots, mask, 128, num_requests,
    rmt_mc_list, rmt_mc_index, rmt_kv_addr)
torch.npu.synchronize()
npu_dsa_gather_rmt_result(h)
```

配套写入（池导出/换出）：[dsa_scatter_rmt](dsa_scatter_rmt.md)。

## 8. 性能特征

- 单边读：对端数据面零 CPU 参与，读路径只有 client 侧 AIV；
- SIMT 组批提交：1024 lane 并行构造 WQE、整组统一发布，单核下发速率较标量
  逐条提交路径为高（同吞吐所需核数成比例下降）；
- GM 直读直写：无 UB staging、无额外拷贝。
