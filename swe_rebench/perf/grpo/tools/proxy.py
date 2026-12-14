"""Loopback OpenAI proxy that sends each request to the replica with the fewest requests in flight.

    python proxy.py --port 18000 http://127.0.0.1:18001 http://127.0.0.1:18002 ...

Rollout-only mode runs one uni-agent driver against all replicas on a node through this proxy. It binds
127.0.0.1 only. Requests are forwarded whole (no streaming); ``/metrics`` and ``/health`` are not proxied, the
benchmark scrapes each replica directly.
"""

from __future__ import annotations

import argparse
import asyncio

from aiohttp import ClientSession, ClientTimeout, web

HOP_HEADERS = {"host", "content-length", "transfer-encoding", "connection"}


def build_app(upstreams: list[str]) -> web.Application:
    inflight = [0] * len(upstreams)
    app = web.Application(client_max_size=1 << 30)

    async def start(app):
        app["session"] = ClientSession(timeout=ClientTimeout(total=None, sock_connect=30))

    async def stop(app):
        await app["session"].close()

    async def forward(request: web.Request) -> web.Response:
        body = await request.read()
        index = min(range(len(upstreams)), key=inflight.__getitem__)
        inflight[index] += 1
        headers = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
        try:
            async with app["session"].request(
                request.method, upstreams[index] + request.path_qs, data=body, headers=headers
            ) as upstream:
                payload = await upstream.read()
                return web.Response(
                    body=payload, status=upstream.status, content_type=upstream.content_type or "application/json"
                )
        finally:
            inflight[index] -= 1

    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    app.router.add_route("*", "/v1/{tail:.*}", forward)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("upstreams", nargs="+")
    args = parser.parse_args()
    web.run_app(
        build_app([u.rstrip("/") for u in args.upstreams]),
        host="127.0.0.1",
        port=args.port,
        access_log=None,
        print=None,
        loop=asyncio.new_event_loop(),
    )


if __name__ == "__main__":
    main()
