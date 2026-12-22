# resolve_vec —— AIV-Direct 向量解析链微基准

形态乙（纯 AIV-Direct 三段流水）**计算段判决实验**。测
`C = 每命中记录的解析链耗时`（MTE2 装载 → V 过滤/压紧 → V 偏移 → GatherDataCopy ×3 随机表收集
→ V WQE 构造 → MTE3 出货），判决向量化计算段能否撑住引擎速率。

## 判读口径

| C（ns/条，loop 权威值） | 判定 |
| --- | --- |
| ≤ 13 | EXCELLENT：2× 引擎余量，形态乙设计文档直启 |
| 13 ~ 26.3 | PASS：≥ 引擎速率（38M/s 参照），可行 |
| > 26.3 | FAIL：计算段成墙 → 按分叉处理（见下） |

锚点：SIMT M0 = 23.3ns/条；旧标量内核 ≈ 112ns/条全链；引擎 = 26.3ns/条。

FAIL 分叉：g1/g2（随机收集）主导 → 补测变体 B（表行整行 MTE2 进 UB 再向量取）；
mask/constr 主导 → 粒度调优复测；变体 B 仍超 → 形态甲（SIMT 计算段保留）。

## 运行

```bash
source /usr/local/Ascend/cann/set_env.sh
./build.sh                          # RV_SOC_VERSION=ascend950dt_<id> 可覆盖板型
build/poc/resolve_vec --device 1    # 基准点：65536 pair / 50% 命中 / rowW 512 / 随机
build/poc/resolve_vec --device 1 --pattern seq      # 顺序收集控制组（量随机惩罚 = C_random − C_seq）
build/poc/resolve_vec --device 1 --hit-rate 1.0     # 最坏载荷
build/poc/resolve_vec --device 1 --row-w 256/1024   # 表行宽扫描
```

## 结构

- `kernel/resolve_vec_kernel.cpp`：fatbin 设备侧单元（符号原名 resolve_vec）。阻塞式单缓冲
  （保守上界）；GetSystemCycle 逐相计时（warmup 轮不计）；状态页经 UB 镜像 + MTE3 整页写回
  （aiv_urma_poc 纪律：裸指针标量 GM 写对 host 不可见）。
- `host/resolve_vec_main.cpp`：dlopen libascendcl + fatbin 显式加载（LAZY_LOAD 优先）+ AIV 下发
  （attr：SCHEM_MODE/TIMEOUT/ENGINE_TYPE=AIV）；数据构造保真（token 随机 / miss 编码 token=-1 /
  seq 模式=块内命中 srcLogical 升序）；host 参照实现全量比对 8 词平面。
- `common/resolve_vec_common.h`：ABI 与状态页布局（两端同源）。

## 已知乐观偏差（C 的下界性质）

1. miss 闸门单比较（真实双闸：token<0||slot<0）；
2. 三层越界校验未向量化；
3. 地址 int32 数学（真实 int64 ~2× 操作）；
4. WQE 词平面出货（真实 SQ 64B/条连续，转置未计）。

主导未知项（随机收集速率）不受影响。工程纪律（参数拍平/朴素 kernel 声明/S_MTE3 同步/
c310 收尾）全部平移自 aiv_urma_poc 真机全 PASS 的方案 B。
