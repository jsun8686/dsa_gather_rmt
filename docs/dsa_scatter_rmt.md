# dsa_scatter_rmt — 批量行流写（本地 HBM → 远端内存段）

## 1. 功能概述

`dsa_scatter_rmt` 将本地 HBM 上的一段连续行流（可选多层级联）批量写入远端内存段：

- **单次 launch 全段路由**：行 → 段映射在核内直算（条带行交错），无需逐段串行
  launch、无需行归属过滤；
- **URMA 单边写**：AIV 直驱远端内存（数据面 server 零 CPU 参与），源直读 GM、
  目的直写远端注册段，无 host 中转、无 UB staging；
- **原生多核**：行区间按核均分，每核独占通信通道，核间零依赖。

与 [dsa_gather_rmt](dsa_gather_rmt.md) 配对使用：scatter 负责池导出/回填（写远端），
gather 负责 miss 记录回源（读远端）。

## 2. 接口定义

### 2.1 提交（torch 层）

```python
from dsa_rmt import npu_dsa_scatter_rmt_submit

handle = npu_dsa_scatter_rmt_submit(
    src,                       # 本地行流（张量或 device 地址）
    rmt_multi_channels,        # [block_dim] int64 通道句柄表（RmtPool.mc_table）
    rmt_seg_base,              # [node_num] int64 远端段基址表（RmtPool.seg_base_table）
    row_lo, row_cnt, row_bytes,
    layer_num=1, per_layer_seg_rows=0, src_layer_stride=0,
    stripe_rows=1, node_num=1, block_dim=1,
)
```

| 参数 | 形状 / dtype | 说明 |
| --- | --- | --- |
| `src` | 行流张量（或 int device 地址） | 本次调用区域的第 0 行对齐（见 3.1 相对寻址） |
| `rmt_multi_channels` | `[block_dim]` int64 | 每核通信通道句柄（`RmtPool.mc_table`） |
| `rmt_seg_base` | `[node_num]` int64 | 每段远端基址（device VA） |
| `row_lo` | int | 写入区间起始行（全局行号） |
| `row_cnt` | int | 行数（`>0`） |
| `row_bytes` | int | 每行字节数（`>0` 且 128B 对齐） |
| `layer_num` | int | 层数（各层共享 `[row_lo, row_lo+row_cnt)` 行区间） |
| `per_layer_seg_rows` | int | 每层每段的行容量（0 = 取 `row_cnt`，即单层） |
| `src_layer_stride` | int | 源层跨距（字节；0 = 取 `row_cnt * row_bytes`） |
| `stripe_rows` | int | 条带宽度（条带行交错路由粒度） |
| `node_num` | int | 远端段数 |
| `block_dim` | int | 并行核数，须等于建链时的 `n_cores` |

返回等待句柄 `DsaRmtOpStatus(status_addr, block_dim)`。

### 2.2 结果校验

```python
torch.npu.synchronize()            # 或 poll/wait 完成后
npu_dsa_scatter_rmt_result(handle)  # 纯读校验：完成位 + 错误码
```

### 2.3 会话门面（推荐入口）

`RmtPool.scatter` 在上述原语之上封装分片与等待：

```python
pool.scatter(src, row_lo, row_cnt, row_bytes, block_dim=4,
             layer_num=1, src_layer_stride=0, wait=True)
```

单次 launch 行数上限 512（SQ 深度保护）：超过自动分片，片间偏移 `src` 基址、
逐片等待后再发下一片（保证源流可复用/释放）。

## 3. 寻址模型

### 3.1 源（本地，相对寻址）

```
第 l 层源基址 = src + l * src_layer_stride
行 row 的源地址 = 第 l 层源基址 + (row - row_lo) * row_bytes
```

`src` 指向**本次调用区域的第 0 行**（即 `row_lo` 对应行），不是行 0；分片提交时
host 侧逐片重算基址，内核内恒为相对寻址。

### 3.2 行 → 段映射（条带行交错）

```
seg   = (row / stripe_rows) % node_num       # 目标段号
segRow = (row / stripe_rows) / node_num      # 段内行号
```

单段布局（`node_num = 1`）时映射简化为线性（`seg = 0`、`segRow = row`）。

### 3.3 目的（远端）

```
行 row 第 l 层的目的地址 = rmt_seg_base[seg] + (l * per_layer_seg_rows + segRow) * row_bytes
```

目的地址须落在对应段的注册区间内（提交层保证 `seg_base` 来自建链下发的注册段）。

## 4. 约束

- `row_bytes` 128B 对齐且为正（URMA WQE 对齐要求）；
- `row_cnt > 0`；`layer_num / node_num / stripe_rows ≥ 1`；
- `rmt_multi_channels` 长度 = `block_dim`，`rmt_seg_base` 长度 = `node_num`，
  均 int64 连续；
- `per_layer_seg_rows * row_bytes` 须容纳 `row_cnt` 对应的段内行数（多层布局由
  调用方保证，内核不做重复防御）。

## 5. 多核并行模型

- 行区间 `[row_lo, row_lo + row_cnt)` 按核均分（尾核 +1），各核遍历全部层；
- 每核一条独立通信通道（独立 Jetty/SQ），核间零依赖、无通信；
- `block_dim = 1` 即单核；`block_dim` 须等于建链时的 `n_cores`。

## 6. 状态页与错误码

状态槽（`status_addr + core_id * 64`）：

- `word0`：非终态低 32 位为阶段码（`0xE2` 初始化 / `0xE3` 队列 / `0xE4` 提交完成）；
  终态 `(1 << 32) | errCode`；
- `word1`：本核搬运行数（终态后有效）。

| 错误码段 | 含义 | 编码 |
| --- | --- | --- |
| `0x2xx` | 行 WQE 追加失败 | 低 8 位为行线性偏移（层×行压缩），`[16:24]` 通信库返回码 |
| `0x4xx` | batch_commit 失败 | `[16:24]` 通信库返回码 |
| `0x5xx` | drain 失败 | 同上 |

## 7. 使用示例

完整示例见 `tests/test_dsa_rmt.py`（scatter → gather round-trip 对拍）。骨架：

```python
import torch
from dsa_rmt import RmtPool

# 1) 建会话（与 dsa_pool_server 握手建链 + fatbin 装载）
pool = RmtPool(server_ip, 27000, device_id=1, n_cores=4)
pool.create(hbm_addr, hbm_size, "build/kernel/dsa_rmt_kernel.o")

# 2) 行流导出：rows 行 × row_bytes 字节写入远端段起始（自动分片 + 逐片等待）
pool.scatter(src_stream, row_lo=0, row_cnt=rows, row_bytes=1024,
             block_dim=4, wait=True)

# 3) 销毁
pool.destroy()
```

读回（miss 回源）用 [dsa_gather_rmt](dsa_gather_rmt.md)。

## 8. 性能特征

- 单边写：server 数据面零 CPU 参与，写路径只有 client 侧 AIV；
- GM 直读直写：无 UB staging、无额外拷贝；
- 批量 WQE：每 32 条 WQEBB 一次 `batch_commit`，在途达 512 条自动界护 `drain`
  （行总数无上界时防 SQ/CQ 溢出），收尾一次 `drain`；
- 条带聚合大 WQE（`sg` 变体，多条带合单 WQE）为预留优化项。
