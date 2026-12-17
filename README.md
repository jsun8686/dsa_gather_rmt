# dsa_rmt — DSA 远端内存算子库

dsa_rmt 提供两个跨 NPU 设备的远端内存搬运算子，基于 AIV 直驱 URMA 批量通信接口
（asc-comm asccomm），数据面单边直达（无 host 中转、无 UB staging）：

- **dsa_gather_rmt**：DSA miss 记录回源。按表驱动从远端内存池批量读取 per-token 的
  KV/RoPE 向量，直写本端 resident 物理块池。
- **dsa_scatter_rmt**：批量块写。将设备侧源物理块按拷贝清单整块写入远端内存
  池目标块（池导出/换出）。

算子详细说明（接口、寻址模型、约束、错误码）见 `docs/`：

- [docs/dsa_gather_rmt.md](docs/dsa_gather_rmt.md)
- [docs/dsa_scatter_rmt.md](docs/dsa_scatter_rmt.md)

## 布局

```
common/    算子 ABI（dsa_rmt_types.h）+ 建链配方/握手协议（dsa_rmt_link.h）+ EID 解析 + hcomm API 头
kernels/   AIV fatbin（dsa_gather_rmt.cpp / dsa_scatter_rmt.cpp + kernel_common.h）
host/      算子启动器（aclrt dlsym + HostArgs launch + 状态页）+ 提交层（校验/launch）
server/    dsa_pool_server：极简远端内存 peer（HBM 段 + 建链，无池管理/无命令协议）
ext/       dsa_rmt_ext._dsa_rmt：client 建链 + 算子 pybind 绑定（单模块）
python/    dsa_rmt 包：torch 两件套原语（ops.py）+ RmtPool 会话门面（pool.py）
tests/     test_dsa_rmt.py：round-trip 一致性 + eager/graph 性能 + 多核矩阵
           bench_io.py：IO 矩阵基准（介质 × block-dim × 单记录字节 → IOPS/带宽）
docs/      算子文档 + IO 性能报告
```

## Python 接口

两层：

- **原语层**（`dsa_rmt.ops`）：`npu_dsa_gather_rmt_submit` / `npu_dsa_scatter_rmt_submit`
  纯提交 + `*_result` 纯读校验（图捕获区间内只调 submit，回放后 synchronize →
  result）；算子语义/参数表见 `docs/`。
- **会话门面**（`dsa_rmt.pool.RmtPool`）：远端内存会话全生命周期（建链/表固化/
  分片搬运/销毁），面向单段恒等布局（rope 融入 kv 记录：`kv_dim` 为 kv 在前、
  rope 拼接在后的整条记录元素数）：

```python
from dsa_rmt import RmtPool

pool = RmtPool(server_ip, 27000, device_id=1, n_cores=4)
pool.create(hbm_addr, hbm_size, "build/kernel/dsa_rmt_kernel.o")   # 建链 + fatbin 装载
pool.bind_layout(block_size=128, kv_dim=576)                       # 固化块布局与地址表（kv 512 + rope 64）
pool.scatter(src_kv, src_blk_list, wait=True)                      # 块表写（自动分片）
pool.destroy()
```

自定义布局（块散布/多段）绕过门面，直接以原语层提交自备地址表。

## 建链

两侧（算子端 client / 资源端 server）按对称公式逐核建链：

- 两侧各建 `n_cores` 个同 EID 独立 endpoint（Jetty/SQ 随 endpoint 隔离，核间并发
  提交物理隔离）；
- 通道 g = `server.ep[g] ↔ client.ep[g]`，**port = base+g**、**名 = tag[_c\<g\>]**
  （两侧对称公式生成，无需带外协商）；
- **内存注册对称**：两侧各在 `ep[g]` 上注册 1 块内存（exchangeAllMems 握手要求
  两侧注册计数相等——非对称注册计数会导致建链失败）；
- 会话 = 一次 TCP 握手（Hello/Welcome），连接保活至客户端销毁（server 见 EOF
  自清、可继续服务下一个客户端）。

## 构建（NPU 机，先 source CANN set_env.sh）

前置：`$ASCEND_HOME_PATH` 按标准布局放置 asccomm 两棵头树（对齐
asc-comm `scripts/package/build_package.sh`），且 impl 树为含通道计数器
write-through 修复的版本（跨内核复用批量句柄时，batch_commit 回写的通道计数器
需 cache flush 刷出，否则连续内核可能静默丢失 WQE）。

```bash
./build.sh all          # server + ext + kernel
# 或分步：./build.sh server | kernel | ext
```

## 运行

```bash
# 资源端（设备 2，段 512MB，控制端口 27000，通道端口基 60001）
./build/server/dsa_pool_server --device 2 --seg-mb 512 --ctrl-port 27000 --port-base 60001

# 算子端（设备 1）：round-trip 一致性 + 性能（单 bd；多核矩阵外层循环）
python -m tests.test_dsa_rmt --server <server_ip>:27000 --device 1 --block-dim 1
for bd in 1 2 4 8; do python -m tests.test_dsa_rmt --server <ip>:27000 --device 1 --block-dim $bd; done

# 大批量档（多核并行 + 大 IO）
python -m tests.test_dsa_rmt --server <ip>:27000 --device 1 --block-dim 8 \
    --bs 16 --query-count 4096 --key-len 16384 --misses-per-req 2048 --mode both --repeat 10
```

注意：server 的 `--seg-mb` 须 ≥ 测试档的池容量（默认档 ~5MB、大批量档 ~512MB）。

## 状态页与错误码

- 每核 64B 槽：`word0 = (doneSeq<<32)|errCode`、`word1 = 搬运作数`；
  非终态低 32 位为阶段码（E2=INIT / E3=QUEUE / E4=COMMIT，超时定位用）。
- 错误码分段：`0x1xx` 参数、`0x2xx` WQE 追加、`0x4xx` commit、`0x5xx` drain
  （`[16:24]` 为通信库返回码）。
