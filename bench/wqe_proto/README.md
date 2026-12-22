# wqe_proto —— 形态乙 P1 原型（直构 WQE + MTE3 批出货 + 门铃 + CQ 自管回收）

形态乙设计文档 §9 的 P1 协议门：不经组批 API，从线协议字直构 read WQE，MTE3 整批
出货到 SQ 环，边界 WQE 经 DWQE 窗口双段 MTE3 拷贝敲铃（载荷先落、头域最后落），
CQ 自管轮询回收。**通信库 fork 的全部语义以自管方式复刻**——P1 通过即可归零 fork。

## 判据（P1 门）

- golden：32768 条 read WQE 数据全对（pattern 逐字校验）+ CQE 全消费（ret=0）
- 速率 ≥ 现版 SIMT 内核 15.2M/s（cLoop 口径，状态页 [8]）
- 几何实测随手落袋：状态页报告 sqDepth/cqDepth/wqeSize/cqeSize（阶段 0 遥测）

## 运行（两节点）

```bash
source /usr/local/Ascend/cann/set_env.sh
./build.sh
# server 节点：
build/poc/wqe_proto --role server --device 0
# client 节点：
build/poc/wqe_proto --role client --peer-ip <server_ip> --device 1

# 门铃模式实验（R2 取证）：mode 0 = MTE3 整窗拷贝（现状）；mode 1 = 标量 posted store
#   落词序镜像 lib ring_batch_dwqe（载荷词先、word0 最后 + dsb）。先跑 mode 0 拿回读
#   证据（ring/window 冷读 MATCH = MTE3 落地、纯触发问题），再跑 mode 1 测标量触发。
build/poc/wqe_proto --role client --peer-ip <server_ip> --device 1 --bell-mode 1
```

## P1 专测风险与判决签名

| 风险 | 签名 | 结论方向 |
| --- | --- | --- |
| R2 MTE3→SQ/窗口引擎可见性/消费顺序 | golden FAIL（数据未到/错位）或 ret=501 | 双段拷贝序不成立 → 退 asccomm stwt 舞步（SIMT 微段） |
| R3 CQ doorbell scalar 写可见性 | ret=501 且卡点 CQE 数 ≈ cqDepth（状态页 [2]/[11]） | 信用返还需真实机制 → P2 设计 driver-VF |
| WQE 头位错 | ret=601（CQE 状态码）或数据错位 | 对照 asccomm_simt_write_sqe_header 逐位复核 |

错误码：101 参数 / 102 几何 / 103 环深 / 201 预留耗尽 / 501 CQ 超时 / 601 CQE 状态 /
701 计数异常（状态页 word0 = 0x1000+ret，word14 现场取证）。

## 结构

- `kernel/wqe_proto_kernel.cpp`：P1 内核（协议五件套全自管：WQE 字位 / try_reserve /
  poll_cq 镜像 / 双段门铃 / CQ doorbell）；S2 为标量构造（KISS，P2 升级 Reg 向量段）。
- `host/`：双角色 main + dlsym API + EID + TCP（aiv_urma_poc 全套平移，真机全 PASS 血统）。
- `include/hcomm/`：hcomm 类型头 vendored 副本（PoC 同源，A5 已回归）。
- `common/wqe_proto_common.h`：ABI + 线协议常量 + 通道几何结构镜像（布局 static_assert 锚定）。

## 与设计文档的对应

§4 S2（标量版）→ S3（MTE3 环出货）→ S4（双段窗口门铃）→ S5（poll_cq 镜像）；
§5 WQE 词映射（w0-w7 常规 + 边界 2-SGE 形态）；§10 R2/R3 即上表。
