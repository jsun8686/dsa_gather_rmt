# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
"""RmtPool：远端内存会话门面（client 侧）。

  create   —— mem_reg（逐核对称注册）→ link（握手 + 逐核通道）→ ops_init（fatbin
              显式链）→ 常驻 device 表固化（mc_table / seg_base_table）
  scatter  —— 行流分片写（单次 launch 行数上限保护，片间平移 src 基址 + 片间等待）
  wait     —— 状态页轮询（超时 + 错误码）
  destroy  —— 逆序清理（mc → unreg → endpoints → 关会话连接；server 见 EOF 自清）

布局约定（调用方契约）：远端段为单段行流（node_num=1，行交错退化），段内两区
（kv 大区 + rope 大区）由调用方按行流排布并自行计算 gather 地址表；本门面只负责
通道/表/搬运，不感知业务布局。
"""

import time

import torch

try:
    import dsa_rmt_ext._dsa_rmt as _dsa_rmt
except ImportError:  # 本地离线单测（未安装扩展包）
    _dsa_rmt = None


def _ptr(x) -> int:
    if isinstance(x, int):
        return x
    dp = getattr(x, "data_ptr", None)
    if dp is None:
        raise TypeError("expect tensor or int address, got {}".format(type(x)))
    return dp()


class RmtPool:
    """远端内存会话（一个 server 会话的 client 侧全生命周期）。"""

    def __init__(self, server_ip: str, server_port: int, device_id: int, n_cores: int = 1,
                 acl_lib: str = "libascendcl.so", hcomm_lib: str = "libhcomm.so",
                 rootinfo_path: str = "/etc/hccl_rootinfo.json", timeout_sec: float = 120.0):
        if _dsa_rmt is None:
            raise RuntimeError("dsa_rmt_ext not installed (NPU host only)")
        self.server_ip = server_ip
        self.server_port = server_port
        self.device_id = device_id
        self.n_cores = n_cores
        self.acl_lib = acl_lib
        self.hcomm_lib = hcomm_lib
        self.rootinfo_path = rootinfo_path
        self.timeout_sec = timeout_sec
        self.mc = []             # [n_cores] 每核 multi_channel_handle（u64 device 地址）
        self.mc_table = None     # int64 [n_cores] device 常驻表（内核 mcTable）
        self.seg_base = 0
        self.seg_size = 0
        self.seg_base_table = None  # int64 [1] device 常驻表（内核 segBaseTbl）
        self._status_base = 0
        self._status_count = 0
        self._status_cursor = 0
        self._scatter_chunk_rows = 512  # 单 launch 行数上限（SQ 深度保护）
        self._created = False

    # ── 生命周期 ────────────────────────────────────────────────────────
    def create(self, hbm_addr: int, hbm_size: int, fatbin_path: str) -> None:
        """建会话：init → 逐核 mem_reg → link（握手+通道）→ ops_init → 表固化。"""
        if self._created:
            raise RuntimeError("pool already created")
        if self.n_cores < 1 or self.n_cores > 48:
            raise ValueError("n_cores must be in [1,48], got %d" % self.n_cores)
        _dsa_rmt.init(self.device_id, self.rootinfo_path, self.acl_lib, self.hcomm_lib, self.n_cores)
        _dsa_rmt.mem_reg(hbm_addr, hbm_size, "dsa_rmt_hbm")
        try:
            mc, seg_base, seg_size, _port_base, _tag = _dsa_rmt.link(self.server_ip, self.server_port)
        except Exception:
            _dsa_rmt.destroy_link()
            raise
        self.mc = list(mc)
        self.seg_base = int(seg_base)
        self.seg_size = int(seg_size)
        _dsa_rmt.ops_init(self.device_id, fatbin_path)
        # 常驻表：CPU 构造再 .to(dev)（规避 torch_npu 直接在 NPU 上建 int64 张量的
        # internal-format 告警）
        dev = torch.device("npu", self.device_id)
        self.mc_table = torch.tensor([int(h) for h in self.mc], dtype=torch.int64).to(dev)
        self.seg_base_table = torch.tensor([self.seg_base], dtype=torch.int64).to(dev)
        self._status_count = 8 * self.n_cores
        self._status_base = _dsa_rmt.alloc_status(self._status_count)
        self._created = True

    def destroy(self) -> None:
        """逆序清理（尽力而为：任一阶段失败仅告警——已通过的校验结论不应被掩盖）。"""
        if not self._created:
            return
        t0 = time.time()

        def _elap():
            return time.time() - t0

        self.mc = []
        self.mc_table = None
        self.seg_base_table = None
        try:
            print("[pool] destroy_link begin (+%.1fs)" % _elap())
            _dsa_rmt.destroy_link()
            print("[pool] destroy_link done (+%.1fs)" % _elap())
        except Exception as e:  # noqa: BLE001
            print("[pool] warn: destroy_link failed: %s" % e)
        try:
            _dsa_rmt.ops_close()
        except Exception as e:  # noqa: BLE001
            print("[pool] warn: ops_close failed: %s" % e)
        self._created = False

    # ── scatter（行流分片写） ────────────────────────────────────────────
    def scatter(self, src, row_lo: int, row_cnt: int, row_bytes: int, block_dim: int = 1,
                layer_num: int = 1, src_layer_stride: int = 0, wait: bool = True) -> int:
        """行流写（row_lo 起的 row_cnt 行 × layer_num 层；分片串行）。

        分片：单次 launch 行数上限 512（SQ 深度保护）；内核源寻址相对本片首行，
        片间平移 src 基址；每片独立 launch + wait 后再发下一片。
        返回最后一片 status 基址（已 wait；再 wait 无害——槽已终态）。
        """
        self._check_created()
        chunk = self._scatter_chunk_rows
        if row_cnt <= chunk:
            st = self._scatter_once(src, row_lo, row_cnt, row_bytes, block_dim, layer_num, src_layer_stride)
            if wait:
                self.wait(st, block_dim=block_dim)
            return st
        st = 0
        for sub_lo in range(0, row_cnt, chunk):
            sub_cnt = min(chunk, row_cnt - sub_lo)
            sub_src = _ptr(src) + sub_lo * row_bytes  # 片间平移 src 基址（内核相对寻址）
            st = self._scatter_once(sub_src, row_lo + sub_lo, sub_cnt, row_bytes, block_dim, layer_num,
                                    src_layer_stride)
            self.wait(st, block_dim=block_dim)
        return st

    def _scatter_once(self, src, row_lo, row_cnt, row_bytes, block_dim, layer_num, src_layer_stride):
        status = self.next_status(block_dim)
        stream = torch.npu.current_stream().npu_stream
        # 单段退化：node_num=1 / per_layer_seg_rows=row_cnt / stripe_rows=1
        # （多段/多层语义经 layer_num×src_layer_stride 保留）
        _dsa_rmt.scatter_submit(self.mc_table.data_ptr(), self.seg_base_table.data_ptr(),
                                int(row_cnt), row_bytes, int(row_lo), int(row_cnt), int(layer_num),
                                _ptr(src), int(src_layer_stride), 1, 1, status, stream, int(block_dim))
        return status

    # ── 状态页 ──────────────────────────────────────────────────────────
    def next_status(self, slots: int = 1) -> int:
        """槽池环形分配（每 block 64B；内核 StatusInit 每次启动重置槽，回卷安全）。"""
        self._check_created()
        if self._status_cursor + slots > self._status_count:
            self._status_cursor = 0
        addr = self._status_base + self._status_cursor * 64
        self._status_cursor = (self._status_cursor + slots) % self._status_count
        return addr

    def wait(self, status: int, timeout_us: int = 60_000_000, block_dim: int = 1) -> None:
        """逐核轮询至终态（超时/错误码显性报错）。"""
        self._check_created()
        for b in range(block_dim):
            rc = _dsa_rmt.poll_status(status + b * 64, timeout_us)
            if rc == -0x1000:
                raise RuntimeError("dsa_rmt poll memcpy failed on block %d" % b)
            if rc == -0x2000:
                words = [_dsa_rmt.peek_status(status + b * 64 + i * 8) for i in range(2)]
                raise RuntimeError("dsa_rmt poll timeout on block %d, slot=[0x%016x 0x%016x]" % (
                    b, words[0], words[1]))
            if rc != 0:
                raise RuntimeError("kernel failed on block %d, errCode=0x%x" % (b, rc & 0xFFFFFFFF))

    def _check_created(self):
        if not self._created:
            raise RuntimeError("pool not created")
