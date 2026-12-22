/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto P1 EID 解析实现（aiv_urma_poc poc_eid.cpp 平移，前缀改名）。
 */

#include "wqe_proto_eid.h"

#include <cctype>
#include <cstdio>
#include <fstream>
#include <sstream>

namespace {
int HexDigit(char c)
{
    if (c >= '0' && c <= '9') {
        return c - '0';
    }
    if (c >= 'a' && c <= 'f') {
        return c - 'a' + 10;
    }
    if (c >= 'A' && c <= 'F') {
        return c - 'A' + 10;
    }
    return -1;
}

int ParseHexEid(const std::string &hex, std::array<uint8_t, WP_EID_LEN> &eid)
{
    if (hex.size() != WP_EID_LEN * 2U) {
        printf("[wp][ERROR] EID hex length must be %u, got %zu\n", WP_EID_LEN * 2U, hex.size());
        return -1;
    }
    for (uint32_t i = 0; i < WP_EID_LEN; i++) {
        const int hi = HexDigit(hex[2U * i]);
        const int lo = HexDigit(hex[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            printf("[wp][ERROR] EID hex contains non-hex char at pos %u: %s\n", 2U * i, hex.c_str());
            return -1;
        }
        eid[i] = static_cast<uint8_t>((hi << 4) | lo);
    }
    return 0;
}

std::string ReadFile(const std::string &path)
{
    std::ifstream f(path);
    if (!f.is_open()) {
        return "";
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}
}  // namespace

std::string WpEidToString(const std::array<uint8_t, WP_EID_LEN> &eid)
{
    static const char *hexTab = "0123456789abcdef";
    std::string s;
    s.reserve(WP_EID_LEN * 2U);
    for (auto b : eid) {
        s.push_back(hexTab[b >> 4]);
        s.push_back(hexTab[b & 0xF]);
    }
    return s;
}

int WpGetEid(const std::string &eidHex, const std::string &rootinfoPath, uint32_t phyDeviceId,
             std::array<uint8_t, WP_EID_LEN> &eid)
{
    eid.fill(0);
    if (!eidHex.empty()) {
        return ParseHexEid(eidHex, eid);
    }

    // rootinfo 简化解析：按 "device_id" 切块，取目标块内第一个 addr_type 为 EID 的 addr。
    const std::string text = ReadFile(rootinfoPath);
    if (text.empty()) {
        printf("[wp][ERROR] rootinfo not readable: %s (use --eid <32hex> to specify manually)\n",
               rootinfoPath.c_str());
        return -1;
    }

    const std::string devKey = "\"device_id\"";
    size_t pos = 0;
    while ((pos = text.find(devKey, pos)) != std::string::npos) {
        const size_t colon = text.find(':', pos + devKey.size());
        if (colon == std::string::npos) {
            break;
        }
        size_t v = colon + 1;
        while (v < text.size() && isspace(static_cast<unsigned char>(text[v]))) {
            v++;
        }
        uint64_t devId = 0;
        bool valid = false;
        while (v < text.size() && isdigit(static_cast<unsigned char>(text[v]))) {
            devId = devId * 10U + static_cast<uint64_t>(text[v] - '0');
            valid = true;
            v++;
        }
        if (!valid) {
            pos = colon;
            continue;
        }
        const size_t next = text.find(devKey, v);
        const size_t blockEnd = (next == std::string::npos) ? text.size() : next;
        if (devId == phyDeviceId) {
            const std::string block = text.substr(v, blockEnd - v);
            const size_t eidMark = block.find("\"EID\"");
            if (eidMark == std::string::npos) {
                printf("[wp][ERROR] device_id %u found in rootinfo but no EID addr in its block\n", phyDeviceId);
                return -1;
            }
            const size_t addrKey = block.find("\"addr\"", eidMark);
            if (addrKey == std::string::npos) {
                printf("[wp][ERROR] EID addr key not found after addr_type EID\n");
                return -1;
            }
            const size_t q1 = block.find('"', addrKey + 6);
            const size_t q2 = (q1 == std::string::npos) ? std::string::npos : block.find('"', q1 + 1);
            if (q1 == std::string::npos || q2 == std::string::npos) {
                printf("[wp][ERROR] malformed addr value near EID entry\n");
                return -1;
            }
            return ParseHexEid(block.substr(q1 + 1, q2 - q1 - 1), eid);
        }
        pos = blockEnd;
    }
    printf("[wp][ERROR] device_id %u not found in rootinfo %s (use --eid to override)\n", phyDeviceId,
           rootinfoPath.c_str());
    return -1;
}
