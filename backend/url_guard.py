"""出站 URL 安全校验（SSRF 防护）。

规则：仅允许 http/https；发请求前校验 host，拒绝 localhost、
环回、私有、链路本地及保留地址（含解析后的所有 IP）。
"""
from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse

_ALLOWED_SCHEMES = {"http", "https"}
_LOCAL_HOSTS = {"localhost", "localhost.localdomain"}


class UnsafeURLError(ValueError):
    pass


def _check_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address, host: str) -> None:
    if (
        ip.is_loopback
        or ip.is_private
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    ):
        raise UnsafeURLError(
            f"目标地址 {host} 解析到受限网段（{ip}），出于安全考虑禁止访问本机、"
            "环回、私有及保留地址。请使用公网可达的模型服务地址。"
        )


def validate_http_url(url: str) -> str:
    """校验 url 可安全访问，返回规范化后的绝对 URL；否则抛 UnsafeURLError。"""
    if not url or not url.strip():
        raise UnsafeURLError("URL 不能为空。")
    parsed = urlparse(url.strip())
    if parsed.scheme not in _ALLOWED_SCHEMES:
        raise UnsafeURLError(f"仅允许 http/https 协议，收到：{parsed.scheme or '(无协议)'}")
    host = parsed.hostname
    if not host:
        raise UnsafeURLError("URL 缺少主机名。")
    if host.lower() in _LOCAL_HOSTS:
        raise UnsafeURLError("禁止访问 localhost 等本机地址，请使用公网可达的模型服务地址。")

    try:
        infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
    except socket.gaierror as exc:
        raise UnsafeURLError(f"无法解析主机名 {host}：{exc}") from exc
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        _check_ip(ip, host)
    return parsed.geturl()
