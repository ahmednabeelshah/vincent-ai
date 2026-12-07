"""In-process load test of the OpenAI-compatible API: uvicorn on a free localhost port + concurrent httpx.AsyncClient.

Closed-loop: `concurrency` workers each issue requests back-to-back until `n_requests` are done.  Reports latency
percentiles (end-to-end; TTFT for streaming), throughput (requests/s, completion tokens/s) and error rate.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
from typing import Any, Callable, Dict, List, Optional

import httpx
import uvicorn


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class InProcessServer:
    """Context manager running a FastAPI app under uvicorn in a daemon thread."""

    def __init__(self, app, port: Optional[int] = None):
        self.port = port or _free_port()
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error", access_log=False))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self) -> "InProcessServer":
        self.thread.start()
        t0 = time.time()
        while not self.server.started:
            if time.time() - t0 > 20:
                raise RuntimeError("uvicorn did not start")
            time.sleep(0.02)
        return self

    def __exit__(self, *exc) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=5)


def _pct(xs: List[float], q: float) -> float:
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = (len(xs) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


async def _run(url: str, n: int, concurrency: int, payload_fn: Callable[[int], Dict[str, Any]], headers: Dict[str, str],
               timeout: float) -> Dict[str, Any]:
    lat, ttft, tokens, errors = [], [], [0], [0]
    counter = iter(range(n))

    async def worker(client: httpx.AsyncClient) -> None:
        for i in counter:
            body = payload_fn(i)
            t0 = time.perf_counter()
            try:
                if body.get("stream"):
                    first = None
                    async with client.stream("POST", "/v1/chat/completions", json=body, headers=headers) as r:
                        if r.status_code != 200:
                            errors[0] += 1
                            continue
                        async for line in r.aiter_lines():
                            if line.startswith("data:") and first is None and '"content": "' in line and '"content": ""' not in line:
                                first = time.perf_counter() - t0
                            if line.startswith("data:") and '"usage"' in line:
                                tokens[0] += json.loads(line[5:])["usage"]["completion_tokens"]
                    ttft.append(first if first is not None else time.perf_counter() - t0)
                else:
                    r = await client.post("/v1/chat/completions", json=body, headers=headers)
                    if r.status_code != 200:
                        errors[0] += 1
                        continue
                    tokens[0] += r.json()["usage"]["completion_tokens"]
                lat.append(time.perf_counter() - t0)
            except httpx.HTTPError:
                errors[0] += 1

    t0 = time.perf_counter()
    async with httpx.AsyncClient(base_url=url, timeout=timeout, limits=httpx.Limits(max_connections=concurrency)) as client:
        await asyncio.gather(*(worker(client) for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    out = {"requests": n, "concurrency": concurrency, "wall_s": wall, "errors": errors[0], "error_rate": errors[0] / n,
           "throughput_rps": len(lat) / wall, "throughput_completion_tok_s": tokens[0] / wall,
           "latency_p50_s": _pct(lat, .5), "latency_p95_s": _pct(lat, .95), "latency_p99_s": _pct(lat, .99),
           "latency_mean_s": sum(lat) / max(1, len(lat))}
    if ttft:
        out.update({"ttft_p50_s": _pct(ttft, .5), "ttft_p95_s": _pct(ttft, .95)})
    return out


def run_load_test(app, n_requests: int = 64, concurrency: int = 8, payload_fn: Optional[Callable[[int], Dict[str, Any]]] = None,
                  headers: Optional[Dict[str, str]] = None, timeout: float = 60.0) -> Dict[str, Any]:
    payload_fn = payload_fn or (lambda i: {"model": "vincent-1", "temperature": 0, "max_tokens": 16,
                                           "messages": [{"role": "user", "content": f"{i % 50}+{(7 * i) % 50}="}]})
    with InProcessServer(app) as srv:
        return asyncio.run(_run(srv.url, n_requests, concurrency, payload_fn, headers or {}, timeout))
