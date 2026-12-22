/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto P1 EID 解析（aiv_urma_poc poc_eid 平移：--eid 直填 / rootinfo 按块解析）。
 */

#ifndef WQE_PROTO_EID_H
#define WQE_PROTO_EID_H

#include <array>
#include <cstdint>
#include <string>

constexpr uint32_t WP_EID_LEN = 16;

std::string WpEidToString(const std::array<uint8_t, WP_EID_LEN> &eid);

int WpGetEid(const std::string &eidHex, const std::string &rootinfoPath, uint32_t phyDeviceId,
             std::array<uint8_t, WP_EID_LEN> &eid);

#endif  // WQE_PROTO_EID_H
