# dsa_gather_rmt — DSA 远端内存算子

从 kv_offload_proto 原型抽离的两个独立算子（AIV 直驱 URMA 批量接口）：

- **dsa_gather_rmt**：DSA miss 记录回源（远端池批量读，表驱动 kv/rope 双区，
  per-token 粒度，pair 按核均分原生多核）
- **dsa_scatter_rmt**：本地 HBM 行流 → 远端段（批量写，行→段核内路由，行区间
  按核均分）

## 布局

```
common/    算子 ABI（dsa_rmt_types.h）+ 建链配方/握手协议（dsa_rmt_link.h）+ EID 解析 + hcomm API 头
kernels/   AIV fatbin（dsa_gather_rmt.cpp / dsa_scatter_rmt.cpp + kvc_common.h）
host/      算子启动器（aclrt dlsym + HostArgs launch + 状态页）+ 提交层（校验/launch）
server/    dsa_pool_server：极简远端内存 peer（HBM 段 + 建链，无池管理/无命令协议）
ext/       dsa_rmt_ext._dsa_rmt：client 建链 + 算子 pybind 绑定（单模块）
python/    dsa_rmt 包：torch 两件套原语（ops.py）+ RmtPool 会话门面（pool.py）
tests/     test_dsa_rmt.py：round-trip 一致性 + eager/graph 性能 + 多核矩阵
```

## 建链（样例15 方式，单对退化）

- 两侧各建 `n_cores` 个同 EID 独立 endpoint（Jetty/SQ 随 endpoint 隔离，核间并发
  提交物理隔离）；
- 通道 g = `server.ep[g] ↔ client.ep[g]`，**port = base+g**、**名 = tag[_c\<g\>]**
  （两侧对称公式生成）；
- **内存注册对称**：两侧各在 `ep[g]` 上注册 1 块内存（exchangeAllMems 握手要求
  两侧注册计数相等——非对称会报 BUFFER count mismatch）；
- 会话 = 一次 TCP 握手（Hello/Welcome），连接保活至客户端销毁（server 见 EOF
  自清、可继续服务下一个客户端）。

## 构建（NPU 机，先 source CANN set_env.sh）

前置：`$ASCEND_HOME_PATH` 按标准布局放置 asccomm 两棵头树（对齐
asc-comm `scripts/package/build_package.sh`），且 impl 树含通道计数器 flush 修复
（asc-comm `asccomm_aiv_urma.h` batch_commit 的 `cache_write_through`——跨内核
复用批量句柄的契约，缺失时连续内核静默丢 WQE）。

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
- 错误码分段：`0x1xx` 参数、`0x2xx/0x3xx` WQE 追加、`0x4xx` commit、`0x5xx` drain
  （`[16:24]` 为通信库返回码）。
