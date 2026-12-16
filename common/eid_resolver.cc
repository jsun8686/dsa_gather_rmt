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

// 解析 "net_layer" 记号后的数值（容忍冒号与换行两侧空白）；mark 指向记号首。
// 返回 false 表示记号后无合法数值。
bool ParseNetLayerValue(const std::string &text, size_t mark, long &value)
{
    constexpr size_t keyLen = sizeof("\"net_layer\"") - 1;
    size_t v = mark + keyLen;
    while (v < text.size() && isspace(static_cast<unsigned char>(text[v]))) {
        v++;
    }
    if (v >= text.size() || text[v] != ':') {
        return false;
    }
    v++;
    while (v < text.size() && isspace(static_cast<unsigned char>(text[v]))) {
        v++;
    }
    bool neg = false;
    if (v < text.size() && text[v] == '-') {
        neg = true;
        v++;
    }
    if (v >= text.size() || !isdigit(static_cast<unsigned char>(text[v]))) {
        return false;
    }
    long val = 0;
    while (v < text.size() && isdigit(static_cast<unsigned char>(text[v]))) {
        val = val * 10 + static_cast<long>(text[v] - '0');
        v++;
    }
    value = neg ? -val : val;
    return true;
}

// CLOS 段（net_layer 值为 1）内按端口数选取聚合 EID：段起点为首个 net_layer==1
// 记号，终点为下一个 "net_layer" 记号或块尾；条目按 "addr_type" 切分，端口数取
// 条目 "ports":[...] 区域内 '/' 的出现次数（每端口名恰一个 '/'，addr/类型/实例
// 名均无 '/'）。eidLayer 语义：1 = 端口数最少的条目（窄平面，本环境双口）；
// 2 = 端口数最多的条目（宽平面聚合，本环境六口）。选取与 rootinfo 排版
// （紧凑/缩进）、plane_id 命名、EID 前缀解耦。
int ResolveClosPlaneEid(const std::string &block, uint32_t phyDeviceId, uint32_t eidLayer,
                        std::array<uint8_t, DSA_RMT_EID_LEN> &eid)
{
    constexpr size_t keyLen = sizeof("\"net_layer\"") - 1;
    size_t pos = 0;
    size_t closMark = std::string::npos;
    while ((pos = block.find("\"net_layer\"", pos)) != std::string::npos) {
        long layer = -1;
        if (ParseNetLayerValue(block, pos, layer) && layer == 1) {
            closMark = pos;
            break;
        }
        pos += keyLen;
    }
    if (closMark == std::string::npos) {
        printf("[dsa_rmt][ERROR] device_id %u: no CLOS (net_layer 1) section in rootinfo block\n",
               phyDeviceId);
        return -1;
    }
    const size_t nextLayer = block.find("\"net_layer\"", closMark + keyLen);
    const size_t closEnd = (nextLayer == std::string::npos) ? block.size() : nextLayer;
    const std::string clos = block.substr(closMark, closEnd - closMark);

    bool have = false;
    size_t bestPorts = 0;
    std::string bestAddr;
    size_t e = 0;
    while ((e = clos.find("\"addr_type\"", e)) != std::string::npos) {
        const size_t next = clos.find("\"addr_type\"", e + 1);
        const size_t end = (next == std::string::npos) ? clos.size() : next;
        const std::string entry = clos.substr(e, end - e);
        const size_t addrKey = entry.find("\"addr\"");
        if (addrKey == std::string::npos) {
            printf("[dsa_rmt][ERROR] device_id %u: CLOS entry has no addr key\n", phyDeviceId);
            return -1;
        }
        const size_t q1 = entry.find('"', addrKey + 6);
        const size_t q2 = (q1 == std::string::npos) ? std::string::npos : entry.find('"', q1 + 1);
        if (q1 == std::string::npos || q2 == std::string::npos) {
            printf("[dsa_rmt][ERROR] device_id %u: malformed addr value in CLOS entry\n", phyDeviceId);
            return -1;
        }
        const std::string addrHex = entry.substr(q1 + 1, q2 - q1 - 1);
        size_t ports = 0;
        const size_t portsKey = entry.find("\"ports\"");
        if (portsKey != std::string::npos) {
            const size_t lb = entry.find('[', portsKey);
            const size_t rb = (lb == std::string::npos) ? std::string::npos : entry.find(']', lb);
            if (lb != std::string::npos && rb != std::string::npos) {
                for (size_t i = lb; i < rb; i++) {
                    if (entry[i] == '/') {
                        ports++;
                    }
                }
            }
        }
        if (!have || (eidLayer == 2 && ports > bestPorts) || (eidLayer == 1 && ports < bestPorts)) {
            have = true;
            bestPorts = ports;
            bestAddr = addrHex;
        }
        e = end;
    }
    if (!have) {
        printf("[dsa_rmt][ERROR] device_id %u: CLOS section has no addr_type entry\n", phyDeviceId);
        return -1;
    }
    printf("[dsa_rmt] CLOS plane selected: ports=%zu eid=%s (layer=%u)\n",
           bestPorts, bestAddr.c_str(), eidLayer);
    return ParseHexEid(bestAddr, eid);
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
    //       "rank_addr_list":[{"addr_type":"EID","addr":"<32hex>","ports":["x/y"],"plane_id":...}]},
    //       { "net_layer":1, "net_type":"CLOS", "rank_addr_list":[
    //       {"addr_type":"EID","addr":"<32hex>","ports":["x/y",...],"plane_id":...}]}]}]
    // 现网存在紧凑/缩进两种排版、plane_id 数字或命名串两种词汇；解析按记号切分，
    // 不依赖排版。解析策略：按 "device_id" 切块，取值等于 phyDeviceId 的块内——
    // eidLayer=0 取第一个 addr_type 为 EID 的 addr（直连段，现行行为）；
    // eidLayer=1/2 取 CLOS 段内端口数最少/最多的聚合 EID（见 ResolveClosPlaneEid）。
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
