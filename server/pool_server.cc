/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * DSA remote-memory operators is licensed under Mulan PSL v2.
 * dsa_pool_server：极简远端内存 peer（持注册内存段 + 逐核对称建链，无池管理/
 * 无命令协议）。一个客户端会话由一次 TCP 握手承载，EOF 结束后可继续服务下一个。
 * 注册段介质：hbm（默认）或 host（mmap 锁页 DRAM，经 halHostRegister 映射为
 * 设备地址后注册；可选 --numa-node 将 host 段页绑定到指定 NUMA 节点）。
 *
 * 用法：
 *   dsa_pool_server --device <id> --seg-mb <size> [--mem-kind hbm|host] [--numa-node <id>]
 *                   [--ctrl-port 27000] [--port-base 60001] [--tag dsa_rmt] [--eid-layer 0|1|2]
 *                   [--acl-lib ...] [--hcomm-lib ...] [--rootinfo /etc/hccl_rootinfo.json]
 *   --eid-layer：EID 选层（0=直连 1=CLOS 窄平面 2=CLOS 宽平面聚合，按端口数
 *                选取，须与 client 一致）
 */

#include <arpa/inet.h>
#include <netinet/in.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "server_link.h"

namespace {

volatile sig_atomic_t g_stop = 0;

void OnSignal(int)
{
    g_stop = 1;
}

void Usage(const char *prog)
{
    printf("Usage: %s --device <id> --seg-mb <size> [--mem-kind hbm|host] [--numa-node <id>]\n"
           "         [--ctrl-port 27000] [--port-base 60001] [--tag dsa_rmt] [--eid-layer 0|1|2]\n"
           "         [--acl-lib libascendcl.so] [--hcomm-lib libhcomm.so] [--rootinfo /etc/hccl_rootinfo.json]\n"
           "       --eid-layer: EID 选层（0=直连 1=CLOS 窄平面 2=CLOS 宽平面聚合，按端口数选取，须与 client 一致）\n",
           prog);
}

}  // namespace

int main(int argc, char **argv)
{
    int device = -1;
    long segMb = 512;
    int ctrlPort = 27000;
    int portBase = 60001;
    std::string tag = "dsa_rmt";
    std::string aclLib = "libascendcl.so";
    std::string hcommLib = "libhcomm.so";
    std::string rootinfo = "/etc/hccl_rootinfo.json";
    std::string memKind = "hbm";
    int numaNode = -1;
    int eidLayer = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (k == "--device") {
            device = atoi(next().c_str());
        } else if (k == "--seg-mb") {
            segMb = atol(next().c_str());
        } else if (k == "--ctrl-port") {
            ctrlPort = atoi(next().c_str());
        } else if (k == "--port-base") {
            portBase = atoi(next().c_str());
        } else if (k == "--tag") {
            tag = next();
        } else if (k == "--acl-lib") {
            aclLib = next();
        } else if (k == "--hcomm-lib") {
            hcommLib = next();
        } else if (k == "--rootinfo") {
            rootinfo = next();
        } else if (k == "--mem-kind") {
            memKind = next();
        } else if (k == "--numa-node") {
            numaNode = atoi(next().c_str());
        } else if (k == "--eid-layer") {
            eidLayer = atoi(next().c_str());
        } else {
            Usage(argv[0]);
            return 1;
        }
    }
    if (device < 0 || segMb <= 0 || ctrlPort <= 0 || portBase <= 0) {
        Usage(argv[0]);
        return 1;
    }
    if (eidLayer < 0 || eidLayer > 2) {
        printf("[server][ERROR] --eid-layer must be in [0,2]\n");
        Usage(argv[0]);
        return 1;
    }
    dsa_rmt::SegKind segKind;
    if (memKind == "hbm") {
        segKind = dsa_rmt::SegKind::SEG_HBM;
    } else if (memKind == "host") {
        segKind = dsa_rmt::SegKind::SEG_HOST;
    } else {
        Usage(argv[0]);
        return 1;
    }
    if (numaNode < -1 || numaNode >= static_cast<int>(sizeof(unsigned long) * 8)) {
        printf("[server][ERROR] --numa-node must be in [0, %d]\n", static_cast<int>(sizeof(unsigned long) * 8) - 1);
        Usage(argv[0]);
        return 1;
    }
    if (numaNode >= 0 && segKind != dsa_rmt::SegKind::SEG_HOST) {
        printf("[server][ERROR] --numa-node only applies to --mem-kind host\n");
        Usage(argv[0]);
        return 1;
    }

    signal(SIGINT, OnSignal);
    signal(SIGTERM, OnSignal);
    signal(SIGPIPE, SIG_IGN);  // 客户端异常退出时 recv 返回 0/−1 而非收 SIGPIPE

    dsa_rmt::RmtServerLink link;
    if (link.Init(hcommLib, aclLib, device, rootinfo, static_cast<uint16_t>(portBase), tag,
                  static_cast<uint32_t>(eidLayer)) != 0) {
        return 1;
    }
    if (link.AllocSeg(static_cast<uint64_t>(segMb) * 1024 * 1024, segKind, numaNode) != 0) {
        return 1;
    }

    const int listenFd = socket(AF_INET, SOCK_STREAM, 0);
    if (listenFd < 0) {
        printf("[server][ERROR] socket failed, errno=%d\n", errno);
        return 1;
    }
    int reuse = 1;
    (void)setsockopt(listenFd, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(static_cast<uint16_t>(ctrlPort));
    if (bind(listenFd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 || listen(listenFd, 1) != 0) {
        printf("[server][ERROR] bind/listen failed, port=%d errno=%d\n", ctrlPort, errno);
        return 1;
    }
    printf("[server] listening, ctrlPort=%d portBase=%d tag=%s seg=%ldMB\n", ctrlPort, portBase, tag.c_str(), segMb);
    fflush(stdout);

    while (!g_stop) {
        const int connFd = accept(listenFd, nullptr, nullptr);
        if (connFd < 0) {
            if (g_stop) {
                break;
            }
            printf("[server][ERROR] accept failed, errno=%d\n", errno);
            continue;
        }
        (void)link.ServeSession(connFd);
        close(connFd);
        fflush(stdout);
    }
    close(listenFd);
    link.Close();
    printf("[server] bye\n");
    return 0;
}
