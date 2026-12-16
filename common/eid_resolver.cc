/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * EID 解析实现：解析 rootinfo（hccl_rootinfo.json），取指定物理设备对应的 EID。
 */

#include "eid_resolver.h"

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

int ParseHexEid(const std::string &hex, std::array<uint8_t, DSA_RMT_EID_LEN> &eid)
{
    if (hex.size() != DSA_RMT_EID_LEN * 2U) {
        printf("[dsa_rmt][ERROR] EID hex length must be %u, got %zu\n", DSA_RMT_EID_LEN * 2U, hex.size());
        return -1;
    }
    for (uint32_t i = 0; i < DSA_RMT_EID_LEN; i++) {
        const int hi = HexDigit(hex[2U * i]);
        const int lo = HexDigit(hex[2U * i + 1U]);
        if (hi < 0 || lo < 0) {
            printf("[dsa_rmt][ERROR] EID hex contains non-hex char at pos %u: %s\n", 2U * i, hex.c_str());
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

// CLOS 段（net_layer:1）内按 plane_id 选取聚合 EID：段起点为 "net_layer":1 标记，
// 终点为下一个 "net_layer" 标记或块尾；条目按 "addr_type" 切分，取含目标
// "plane_id" 的条目内 "addr" 的引号值。
int ResolveClosPlaneEid(const std::string &block, uint32_t phyDeviceId, uint32_t planeId,
                        std::array<uint8_t, DSA_RMT_EID_LEN> &eid)
{
    const size_t closMark = block.find("\"net_layer\":1");
    if (closMark == std::string::npos) {
        printf("[dsa_rmt][ERROR] device_id %u: no CLOS (net_layer:1) section in rootinfo block\n",
               phyDeviceId);
        return -1;
    }
    const size_t nextLayer = block.find("\"net_layer\"", closMark + 1);
    const size_t closEnd = (nextLayer == std::string::npos) ? block.size() : nextLayer;
    const std::string clos = block.substr(closMark, closEnd - closMark);
    const std::string planeKey = "\"plane_id\":\"" + std::to_string(planeId) + "\"";
    size_t pos = 0;
    while ((pos = clos.find("\"addr_type\"", pos)) != std::string::npos) {
        const size_t next = clos.find("\"addr_type\"", pos + 1);
        const size_t end = (next == std::string::npos) ? clos.size() : next;
        const std::string entry = clos.substr(pos, end - pos);
        if (entry.find(planeKey) != std::string::npos) {
            const size_t addrKey = entry.find("\"addr\"");
            if (addrKey == std::string::npos) {
                printf("[dsa_rmt][ERROR] device_id %u: CLOS plane_id %u entry has no addr key\n",
                       phyDeviceId, planeId);
                return -1;
            }
            const size_t q1 = entry.find('"', addrKey + 6);
            const size_t q2 = (q1 == std::string::npos) ? std::string::npos : entry.find('"', q1 + 1);
            if (q1 == std::string::npos || q2 == std::string::npos) {
                printf("[dsa_rmt][ERROR] device_id %u: malformed addr value in CLOS plane_id %u entry\n",
                       phyDeviceId, planeId);
                return -1;
            }
            return ParseHexEid(entry.substr(q1 + 1, q2 - q1 - 1), eid);
        }
        pos = end;
    }
    printf("[dsa_rmt][ERROR] device_id %u: CLOS section has no entry with plane_id=%u\n",
           phyDeviceId, planeId);
    return -1;
}
}  // namespace

std::string DsaRmtEidToString(const std::array<uint8_t, DSA_RMT_EID_LEN> &eid)
{
    static const char *hexTab = "0123456789abcdef";
    std::string s;
    s.reserve(DSA_RMT_EID_LEN * 2U);
    for (auto b : eid) {
        s.push_back(hexTab[b >> 4]);
        s.push_back(hexTab[b & 0xF]);
    }
    return s;
}

int DsaRmtResolveEid(const std::string &rootinfoPath, uint32_t phyDeviceId,
                     std::array<uint8_t, DSA_RMT_EID_LEN> &eid, uint32_t eidLayer)
{
    eid.fill(0);

    // rootinfo 结构（hccl_rootinfo.json）：
    //   ... "rank_list":[{ "device_id":N, "level_list":[{ "net_layer":0, "net_type":"TOPO_FILE_DESC",
    //       "rank_addr_list":[{"addr_type":"EID","addr":"<32hex>",...}]},
    //       { "net_layer":1, "net_type":"CLOS", "rank_addr_list":[
    //       {"addr_type":"EID","addr":"<32hex>","ports":[...],"plane_id":"1|2"}]}]}]
    // 解析策略：按 "device_id" 切块，取值等于 phyDeviceId 的块内——eidLayer=0 取
    // 第一个 addr_type 为 EID 的 addr（直连段，现行行为）；eidLayer=1/2 取 CLOS 段
    // 内 plane_id 匹配的聚合 EID。
    const std::string text = ReadFile(rootinfoPath);
    if (text.empty()) {
        printf("[dsa_rmt][ERROR] rootinfo not readable: %s\n", rootinfoPath.c_str());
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
        // 块范围：从当前 device_id 到下一个 device_id（或串尾）
        const size_t next = text.find(devKey, v);
        const size_t blockEnd = (next == std::string::npos) ? text.size() : next;
        if (devId == phyDeviceId) {
            const std::string block = text.substr(v, blockEnd - v);
            if (eidLayer != 0) {
                return ResolveClosPlaneEid(block, phyDeviceId, eidLayer, eid);
            }
            const size_t eidMark = block.find("\"EID\"");
            if (eidMark == std::string::npos) {
                printf("[dsa_rmt][ERROR] device_id %u found in rootinfo but no EID addr in its block\n",
                       phyDeviceId);
                return -1;
            }
            const size_t addrKey = block.find("\"addr\"", eidMark);
            if (addrKey == std::string::npos) {
                printf("[dsa_rmt][ERROR] EID addr key not found after addr_type EID\n");
                return -1;
            }
            const size_t q1 = block.find('"', addrKey + 6);
            const size_t q2 = (q1 == std::string::npos) ? std::string::npos : block.find('"', q1 + 1);
            if (q1 == std::string::npos || q2 == std::string::npos) {
                printf("[dsa_rmt][ERROR] malformed addr value near EID entry\n");
                return -1;
            }
            return ParseHexEid(block.substr(q1 + 1, q2 - q1 - 1), eid);
        }
        pos = blockEnd;
    }
    printf("[dsa_rmt][ERROR] device_id %u not found in rootinfo %s\n", phyDeviceId, rootinfoPath.c_str());
    return -1;
}
