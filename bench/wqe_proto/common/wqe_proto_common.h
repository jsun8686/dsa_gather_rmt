/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto（形态乙 P1 原型）：直构 WQE + MTE3 批出货 + 门铃 + CQ 自管回收的
 * 最小协议闭环。host/kernel 共用定义。
 *
 * P1 判据：单核 32768 条 read WQE golden PASS（数据按 pattern 到达 + CQE 全消费）
 * + 速率 ≥ 现版 SIMT 内核 15.2M/s。协议正确性优先，性能次之（S2 为标量构造，
 * Reg 向量化留给 P2）。
 *
 * WQE 线协议（asccomm_simt_urma.h 源码镜像，逐字段锚点见 kernel 注释）：
 *   w0 = bb_idx[15:0] | flag[23:16] | 1<<28 | 1<<29 | owner<<31 | opcode<<40 | ilen<<54
 *   w1 = tp_id[23:0] | sge_num[31:24] | rmt_jetty_or_seg_id[51:32]
 *   w2/w3 = remote EID l/h
 *   w4 = token value
 *   w5 = remote_addr（read 的源）
 *   w6 = len | token_id<<32（SGE1）
 *   w7 = local_addr（read 的目的）
 */

#ifndef WQE_PROTO_COMMON_H
#define WQE_PROTO_COMMON_H

#include <cstdint>

// ── 线协议常量（锚点 asccomm_inner_def.h:89-92 / asccomm_simt_urma.h:47/82-87）──
constexpr uint32_t WP_WQE_BB_SIZE = 64;        // ASCCOMM_URMA_WQE_BB_SIZE
constexpr uint32_t WP_DWQE_SIZE = 128;         // ASCCOMM_URMA_DWQE_SIZE
constexpr uint32_t WP_DWQE_DB_OFFSET = 0x80;   // ASCCOMM_URMA_DWQE_DB_OFFSET（窗口在 dbVa-0x80）
constexpr uint32_t WP_SQE_WORDS = 6;           // sizeof(asccomm_urma_sqe_ctx)=48B / 8
constexpr uint32_t WP_SGE_WORDS = 2;           // sizeof(asccomm_urma_sge_ctx)=16B / 8
constexpr uint32_t WP_BB_WORDS = 8;
constexpr uint32_t WP_WQE_FLAG = 0x2D;               // odr=5|fence=1|cqe=1（E3 回读实测的库默认 READ 配置；
                                                        // 用法 (WP_WQE_FLAG<<16)；位图=odr(0-2)|fence<<3|se<<4|cqe<<5|inline<<6）
constexpr uint32_t WP_OP_READ = 6;             // asccomm_urma_op_code::READ
constexpr uint32_t WP_OP_NOP = 0x11;           // asccomm_urma_op_code::NOP

// ── WpChannelEntity（实体层）：u64 指针字段镜像——库 ChannelEntity 的指针型字段在设备
//    编译触发 "pointer address space cast" 后端错误，故实体层用 u64 镜像（实证可编译、
//    偏移被库 static_assert 锚定：sqContextAddr@80/cqContextAddr@88/remoteBufferAddr@72）。
//    SqContext/CqContext/RegedBufferEntity 三个 Wp 镜像已退役——内核上下文层已换库类型
//    asc::*（修 tokenId 偏移：镜像 bufferInfo 多套一层 type → rma 联合体 +8 → 读 0，
//    库实测 0x010bb——勿再用于内核侧读取！）──
// CommAbiHeader（asccomm_inner_def.h:133-138）
struct WpAbiHeader {
    uint32_t version;
    uint32_t magicWord;
    uint32_t size;
    uint32_t reserved;
};

// RegedBufferEntity 的 RMA 子结构（asccomm_inner_def.h:179-208）
struct WpProtectionInfo {
    int32_t type;               // ProtectionType：PROTECTION_TYPE_UB = 1
    union {
        struct {
            uint32_t tokenId;
            uint32_t tokenValue;
        } ub;
        uint8_t raws[24];
    } memInfo;
};
struct WpBufferInfo {
    int32_t type;               // RegedBufferType：REGED_BUFFER_RMA = 1
    union {
        struct {
            uint64_t addr;
            uint64_t size;
            WpProtectionInfo protectionInfo;
        } rma;
        uint8_t raws[56];
    } u;
};
struct WpRegedBufferEntity {
    int32_t type;
    uint8_t pad1[4];            // union 对齐
    WpBufferInfo bufferInfo;
    uint8_t pad2[36];           // 补齐 64B（RegedBufferEntity // 64B）
};

// SqContext.ubJfs（asccomm_inner_def.h:237-250；type=SQ_CONTEXT_TYPE_UB_JFS=0）
struct WpSqContext {
    int32_t type;
    uint8_t pad[4];
    struct {
        uint64_t sqVa;
        uint64_t headAddr;
        uint64_t tailAddr;
        uint64_t dbVa;
        uint32_t jfsID;
        uint32_t wqeSize;
        uint32_t sqDepth;
        uint32_t tpID;
        uint8_t remoteEID[16];
    } ubJfs;
};

// CqContext.ubJfc（asccomm_inner_def.h:267-278；type=CQ_CONTEXT_TYPE_UB_JFC=0）
struct WpCqContext {
    int32_t type;
    uint8_t pad[4];
    struct {
        uint64_t scqVa;
        uint64_t headAddr;
        uint64_t tailAddr;
        uint64_t dbVa;
        uint32_t jfcID;
        uint32_t cqeSize;
        uint32_t cqDepth;
    } ubJfc;
};

// 通道实体视图（asccomm_simt_inner_def.h:57-82 的等价字段面；偏移同源）
struct WpChannelEntity {
    WpAbiHeader abiHeader;      // 16B
    int32_t engine;
    int32_t protocol;
    uint32_t localNotifyNum;
    uint32_t remoteNotifyNum;
    uint32_t localBufferNum;
    uint32_t remoteBufferNum;
    uint32_t sqNum;
    uint32_t cqNum;
    uint64_t localNotifyAddr;
    uint64_t remoteNotifyAddr;
    uint64_t localBufferAddr;
    uint64_t remoteBufferAddr;
    uint64_t sqContextAddr;
    uint64_t cqContextAddr;
};
static_assert(sizeof(WpChannelEntity) == 96, "WpChannelEntity 布局锚定 asccomm_simt_channel_entity 头 96B");

// ── kernel 参数（7 个拍平标量 + 尾槽 = 8 槽）──
// wqe_proto(channel, localBase, remoteBase, recBytes, nRecords, statusAddr, batchSize)

// ── 状态页 256B（32 × u64，MTE3 整页写回——PoC 纪律）──
//  [0]  0xE1=已进入 / 0=完成 / 0x1000+ret=失败（101=参数 102=几何 103=环深 201=预留
//       耗尽 501=CQ 轮询超时 601=CQE 状态错 701=计数异常）
//  [1]  sqDepth  [2] cqDepth  [3] wqeSize | cqeSize<<16
//  [4]  cConstr  [5] cShip  [6] cBell  [7] cPoll  [8] cLoop（稳态周期累计）
//  [9]  nRecords  [10] 完成批数  [11] postedCqe 累计  [12] sq_tail 终值
//  [13] 0x57504550524F21FF 魔数  [14] 首错现场 word  [15] 预留
//  ── 取证页（word 16 起，失败/末次现场；host 据此 D2H dump 三区域）──
//  [16] 0x464F52454E315150 取证魔数  [17] sqVa  [18] window(dbVa-0x80)  [19] dbVa
//  [20] cqVa(scqVa)  [21] headAddr  [22] sqTailAddr  [23] cqDb  [24] cqTailAddr
//  [25] 末次 headVal  [26] 末次 cqConsume  [27] 末次批 head0（环起始 BB）
//  [28] 末次边界 WQE word0（窗口期望值） [29] 末次 nReg  [30/31] 预留
//  ── 回读页（word 32 起，内核冷读判 MTE3/标量写落地；host D2H 对内部 VA 无效）──
//  [32] 回读环首 WQE w0  [33] w1  [34] 回读窗口 w0  [35] w1  [36] 环首 w0 期望（内核侧）
//  [37] bellMode  [38/39] 预留
constexpr uint64_t WP_STAGE_ENTERED = 0xE1;
constexpr uint64_t WP_STATUS_FAIL_BASE = 0x1000;
constexpr uint64_t WP_STATUS_MAGIC = 0x57504550524F21FFULL;
constexpr uint64_t WP_FORENSIC_MAGIC = 0x464F52454E315150ULL;

constexpr uint32_t WP_MAX_CQ_RETRY = 100000000U;  // CQE 等待重试上限（~1GHz，约 100ms/条）
constexpr uint32_t WP_DEFAULT_BATCH = 256;
constexpr uint32_t WP_HCOMM_WS_SIZE = 512;        // HCOMM_URMA_TMP_BUF_SIZE（PoC 同款，32B 对齐由 TBuf 保证）

#endif  // WQE_PROTO_COMMON_H
