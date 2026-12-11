/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * EID 解析（client ext 与 server 共用）：rootinfo（默认 /etc/hccl_rootinfo.json）
 * 内按 device_id == phyId 的 rank 块取第一个 addr_type 为 EID 的 addr（32 hex = 16B）。
 */

#ifndef DSA_RMT_EID_RESOLVER_H
#define DSA_RMT_EID_RESOLVER_H

#include <array>
#include <cstdint>
#include <string>

constexpr uint32_t DSA_RMT_EID_LEN = 16;

// 解析 phyDeviceId 对应的 EID；失败返回 -1（错误信息已打印）
int DsaRmtResolveEid(const std::string &rootinfoPath, uint32_t phyDeviceId,
                     std::array<uint8_t, DSA_RMT_EID_LEN> &eid);

std::string DsaRmtEidToString(const std::array<uint8_t, DSA_RMT_EID_LEN> &eid);

#endif  // DSA_RMT_EID_RESOLVER_H
