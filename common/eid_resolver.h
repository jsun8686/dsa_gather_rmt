/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * EID 解析（client ext 与 server 共用）：rootinfo（默认 /etc/hccl_rootinfo.json）
 * 内按 device_id == phyId 的 rank 块选取 EID（32 hex = 16B）。
 * eidLayer 取值：0 = 直连段（net_layer 0）第一个 EID（默认，现行行为）；
 * 1 / 2 = CLOS 段（net_layer 1）内端口数最少 / 最多的聚合 EID（本环境分别
 * 对应双口窄平面与六口宽平面）；选取按端口数，与 rootinfo 排版、plane_id
 * 命名、EID 前缀解耦。
 */

#ifndef DSA_RMT_EID_RESOLVER_H
#define DSA_RMT_EID_RESOLVER_H

#include <array>
#include <cstdint>
#include <string>

constexpr uint32_t DSA_RMT_EID_LEN = 16;

// 解析 phyDeviceId 对应的 EID（eidLayer 语义见文件头）；失败返回 -1（错误信息已打印）
int DsaRmtResolveEid(const std::string &rootinfoPath, uint32_t phyDeviceId,
                     std::array<uint8_t, DSA_RMT_EID_LEN> &eid, uint32_t eidLayer = 0);

std::string DsaRmtEidToString(const std::array<uint8_t, DSA_RMT_EID_LEN> &eid);

#endif  // DSA_RMT_EID_RESOLVER_H
