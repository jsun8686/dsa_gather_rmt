# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
# DSA remote-memory operators is licensed under Mulan PSL v2.
"""RmtPool：远端内存会话门面（client 侧）。

  create      —— mem_reg（逐核对称注册）→ link（握手 + 逐核通道）→ ops_init
                  （fatbin 显式链）→ 常驻 device 表固化（mc_table）
  bind_layout —— 固化远端段块布局（恒等单区：[P 块]，每块 BS 条 kv 记录，
                  rope 融入 kv buffer，块基址表常驻 device）
  scatter     —— 块表写（拷贝清单整块写入；分片保护 + 片间等待）
  wait        —— 状态页轮询（超时 + 错误码）
  destroy     —— 逆序清理（mc → unreg → endpoints → 关会话连接；server 见 EOF 自清）

布局约定（调用方契约）：远端段为块管理单段池，bind_layout 固化恒等单区布局
（rope 融入 kv buffer：kv_dim = kv 在前、rope 拼接在后的整条记录元素数）；
自定义布局（块散布/多段）时直接经 ops.py 原语提交自备地址表，本门面只负责
通道/表/搬运，不感知业务布局。
"""

import time

import torch

try:
    import dsa_rmt_ext._dsa_rmt as _dsa_rmt
except ImportError:  # 本地离线单测（未安装扩展包）
    _dsa_rmt = None


class RmtPool:
    """远端内存会话（一个 server 会话的 client 侧全生命周期）。"""

    def __init__(self, server_ip: str, server_port: int, device_id: int, n_cores: int = 1,
                 channels_per_core: int = 1, acl_lib: str = "libascendcl.so",
                 hcomm_lib: str = "libhcomm.so",
                 rootinfo_path: str = "/etc/hccl_rootinfo.json", timeout_sec: float = 120.0):
        if _dsa_rmt is None:
            raise RuntimeError("dsa_rmt_ext not installed (NPU host only)")
        self.server_ip = server_ip
        self.server_port = server_port
        self.device_id = device_id
        self.n_cores = n_cores
        self.channels_per_core = channels_per_core  # 每核通道数（多段路由，1..8；上层控制）
        self.acl_lib = acl_lib
        self.hcomm_lib = hcomm_lib
        self.rootinfo_path = rootinfo_path
        self.timeout_sec = timeout_sec
        self.mc = []             # [n_cores*n_channels] 每实体 multi_channel_handle（u64 device 地址，每实体 1 通道）
        self.mc_table = None     # int64 [n_cores*n_channels] gather 用平铺实体表（内核 rmtMultiChannels）
        self.mc_table_ch0 = None  # int64 [n_cores] scatter 用 ch0 实体表（scatter 内核读每核首实体）
        self.seg_base = 0
        self.seg_size = 0
        self.layout = None       # bind_layout 固化的块布局参数（dict）
        self.kv_addr = None      # int64 [P] 目标块远端 kv 区基址表（恒等布局，rope 融入）
        self.route = None        # int64 [P] 目标块段号表（单段恒 0）
        self._status_base = 0
        self._status_count = 0
        self._status_cursor = 0
        self._scatter_chunk_blks = 1024  # 单次 launch 块数上限（防御性分片）
        self._created = False

    # ── 生命周期 ────────────────────────────────────────────────────────
    def create(self, hbm_addr: int, hbm_size: int, fatbin_path: str) -> None:
        """建会话：init（每核 nCh endpoint）→ 逐 endpoint mem_reg → link（握手 +
        每 (g,n) 一实体）→ ops_init → 表固化。"""
        if self._created:
            raise RuntimeError("pool already created")
        if self.n_cores < 1 or self.n_cores > 48:
            raise ValueError("n_cores must be in [1,48], got %d" % self.n_cores)
        if self.channels_per_core < 1 or self.channels_per_core > 8:
            raise ValueError("channels_per_core must be in [1,8], got %d" % self.channels_per_core)
        _dsa_rmt.init(self.device_id, self.rootinfo_path, self.acl_lib, self.hcomm_lib, self.n_cores,
                      self.channels_per_core)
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
        # internal-format 告警）。gather 表 = 平铺 [n_cores*n_ch]；scatter 表 = 每核 ch0
        dev = torch.device("npu", self.device_id)
        self.mc_table = torch.tensor([int(h) for h in self.mc], dtype=torch.int64).to(dev)
        self.mc_table_ch0 = torch.tensor(
            [int(self.mc[i * self.channels_per_core]) for i in range(self.n_cores)],
            dtype=torch.int64).to(dev)
        self._status_count = 8 * self.n_cores
        self._status_base = _dsa_rmt.alloc_status(self._status_count)
        self._created = True

    def bind_layout(self, block_size: int, kv_dim: int, kv_elem_size: int = 2) -> None:
        """固化远端段块布局（恒等单区）：[P 块]，每块 block_size 条 kv 记录。

        kv_dim = kv 在前、rope 拼接在后的整条记录元素数；
        P = 段容量取整块数；块基址表常驻 device（scatter/gather 共用）。
        """
        self._check_created()
        kv_blk = block_size * kv_dim * kv_elem_size
        blocks = self.seg_size // kv_blk
        if blocks <= 0:
            raise ValueError("segment %d bytes too small for one block (%d bytes)" % (
                self.seg_size, kv_blk))
        dev = torch.device("npu", self.device_id)
        ar = torch.arange(blocks, dtype=torch.int64)
        self.layout = dict(block_size=int(block_size), kv_dim=int(kv_dim),
                           kv_elem_size=int(kv_elem_size), blocks=int(blocks))
        self.kv_addr = (self.seg_base + ar * kv_blk).to(dev)
        self.route = torch.zeros(blocks, dtype=torch.int64).to(dev)

    def destroy(self) -> None:
        """逆序清理（尽力而为：任一阶段失败仅告警——已通过的校验结论不应被掩盖）。"""
        if not self._created:
            return
        t0 = time.time()

        def _elap():
            return time.time() - t0

        self.mc = []
        self.mc_table = None
        self.mc_table_ch0 = None
        self.layout = None
        self.kv_addr = None
        self.route = None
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

    # ── scatter（块表写） ────────────────────────────────────────────────
    def scatter(self, src_kv, src_blk_list=None, dst_blk_list=None,
                wait: bool = True) -> int:
        """块表写：将 src_blk_list 指定的源物理块整块写入远端目标块。

        src_kv 为设备侧源 KV 物理块池（[P, block_size, 1, kv_dim]，rope 融入）；
        dst_blk_list 默认与 src_blk_list 相同（恒等映射）；须先 bind_layout。
        单次 launch 块数上限 1024（防御性分片；内核在途界护支持任意总量），
        片间等待。返回最后一片 status 基址（已 wait；再 wait 无害——槽已终态）。
        """
        self._check_created()
        if self.layout is None:
            raise RuntimeError("bind_layout required before scatter")
        dev = torch.device("npu", self.device_id)
        if src_blk_list is None:
            src_blk_list = torch.arange(int(src_kv.shape[0]), dtype=torch.int32, device=dev)
        src_blk_list = src_blk_list.to(torch.int32)
        dst_blk_list = (src_blk_list if dst_blk_list is None else dst_blk_list.to(torch.int32))
        chunk = self._scatter_chunk_blks
        st = 0
        for lo in range(0, int(src_blk_list.shape[0]), chunk):
            sub = slice(lo, lo + chunk)
            st = self._scatter_once(src_kv, src_blk_list[sub], dst_blk_list[sub])
            if wait:
                self.wait(st, block_dim=self.n_cores)
        return st

    def _scatter_once(self, src_kv, src_blk_list, dst_blk_list):
        status = self.next_status(self.n_cores)
        stream = torch.npu.current_stream().npu_stream
        lay = self.layout
        _dsa_rmt.scatter_submit(src_kv.data_ptr(), src_blk_list.data_ptr(),
                                dst_blk_list.data_ptr(), self.mc_table_ch0.data_ptr(), self.route.data_ptr(),
                                self.kv_addr.data_ptr(), status,
                                int(src_blk_list.shape[0]), lay["block_size"], lay["kv_dim"],
                                lay["kv_elem_size"],
                                int(src_kv.shape[0]), lay["blocks"], stream, self.n_cores)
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
