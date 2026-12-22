/*
 * Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
 * wqe_proto P1 极简阻塞 TCP 带外通道（aiv_urma_poc poc_tcp 平移）。
 */

#ifndef WQE_PROTO_TCP_H
#define WQE_PROTO_TCP_H

#include <cstdint>
#include <string>

class WpTcp {
public:
    static int ListenAndAccept(uint16_t port, std::string &err);
    static int Connect(const std::string &ip, uint16_t port, std::string &err);
    static int SendAll(int fd, const void *buf, size_t len);
    static int RecvAll(int fd, void *buf, size_t len);
    static void Close(int fd);
};

#endif  // WQE_PROTO_TCP_H
