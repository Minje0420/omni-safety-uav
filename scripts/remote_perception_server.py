#!/usr/bin/env python3
"""Run the authenticated remote perception transport around an existing backend adapter."""

from __future__ import annotations

import argparse
import ipaddress
import ssl
from pathlib import Path

from omni_safety.remote_transport import RemotePerceptionServer, load_backend


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def inside_project(value: str | Path) -> Path:
    path = (PROJECT_ROOT / value).resolve()
    if not path.is_relative_to(PROJECT_ROOT):
        raise ValueError("server key and certificate files must be stored inside the project")
    return path


def is_loopback(host: str) -> bool:
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", required=True, help="package.module:factory")
    parser.add_argument("--key-file", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8765, type=int)
    parser.add_argument("--tls-cert")
    parser.add_argument("--tls-key")
    args = parser.parse_args()
    if bool(args.tls_cert) != bool(args.tls_key):
        raise ValueError("--tls-cert and --tls-key must be supplied together")
    if not is_loopback(args.host) and not args.tls_cert:
        raise ValueError("a non-loopback server bind requires TLS")
    key = inside_project(args.key_file).read_bytes().strip()
    backend = load_backend(args.backend)
    server = RemotePerceptionServer((args.host, args.port), backend, key)
    scheme = "http"
    if args.tls_cert:
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.load_cert_chain(
            certfile=inside_project(args.tls_cert),
            keyfile=inside_project(args.tls_key),
        )
        server.socket = context.wrap_socket(server.socket, server_side=True)
        scheme = "https"
    print(f"remote perception listening on {scheme}://{args.host}:{args.port}")
    try:
        server.serve_forever()
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
