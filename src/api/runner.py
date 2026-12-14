"""Run API networking on a Windows loop with reliable socket cleanup."""

from __future__ import annotations

import argparse
import asyncio
import os
import ipaddress
import sys

import uvicorn


def api_event_loop() -> asyncio.AbstractEventLoop:
    """Create the API loop; native Windows work uses separate owned processes."""
    loop = (
        asyncio.SelectorEventLoop()
        if sys.platform == "win32"
        else asyncio.new_event_loop()
    )
    asyncio.set_event_loop(loop)
    return loop


def main(argv: list[str] | None = None) -> None:
    """Start a bounded single-process API server with explicit network settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--ssl-certfile")
    parser.add_argument("--ssl-keyfile")
    args = parser.parse_args(argv)
    if bool(args.ssl_certfile) != bool(args.ssl_keyfile):
        parser.error("TLS requires both certificate and private key")
    try:
        loopback = (
            args.host == "localhost" or ipaddress.ip_address(args.host).is_loopback
        )
    except ValueError:
        loopback = False
    if loopback:
        host = f"[{args.host}]" if ":" in args.host else args.host
        scheme = "https" if args.ssl_certfile else "http"
        os.environ["RS_LOCAL_STUDIO_ORIGIN"] = f"{scheme}://{host}:{args.port}"
    forwarded_allow_ips = os.environ.get("FORWARDED_ALLOW_IPS", "").strip() or None
    config = uvicorn.Config(
        "src.api.server:app",
        host=args.host,
        port=args.port,
        ssl_certfile=args.ssl_certfile,
        ssl_keyfile=args.ssl_keyfile,
        proxy_headers=bool(forwarded_allow_ips),
        forwarded_allow_ips=forwarded_allow_ips,
        limit_concurrency=128,
        ws_max_size=65536,
        ws_max_queue=16,
    )
    server = uvicorn.Server(config)
    with asyncio.Runner(loop_factory=api_event_loop) as runner:
        runner.run(server.serve())


if __name__ == "__main__":
    main()
