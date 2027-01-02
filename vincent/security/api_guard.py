"""API abuse prevention for `vincent.serve` as a pure ASGI middleware (works with streaming responses).

Controls (all configurable in `GuardConfig`), applied in this order before the request reaches FastAPI:
  1. per-IP *and* per-key token buckets (rate r tokens/s, burst b). Bucket math: tokens(t) = min(b, tokens(t0) + r (t - t0));
     a request costs 1 token; when tokens < 1 -> 429 with Retry-After = ceil((1 - tokens) / r). Limiting by IP as well as
     by key stops an attacker from rotating fake keys to get fresh buckets. Keys are stored as SHA-256 prefixes, never raw.
     Bucket tables are bounded LRUs (`max_clients`), so millions of distinct clients cannot exhaust memory.
  2. global and per-client concurrency caps (in-flight requests incl. open SSE streams) -> 503 / 429.
  3. request size: Content-Length and the actually streamed body are both capped -> 413.
  4. JSON bodies: nesting depth scanned on raw bytes *before* parsing (deep JSON otherwise hits Python's recursion limit
     inside the server) -> 400; `max_tokens` validated (int >= 1) and capped (clamp or reject); `messages` count and total
     content length capped -> 400.
Health endpoints are exempt from limits. Clients are identified by the socket peer address; X-Forwarded-For is only
honoured when `trust_forwarded_for` is set (i.e. behind a proxy you control) - otherwise it is spoofable.
"""
from __future__ import annotations

import hashlib
import json
import math
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional, Tuple


@dataclass
class GuardConfig:
    rate_per_s: float = 5.0
    burst: int = 20
    key_rate_per_s: float = 10.0
    key_burst: int = 40
    max_body_bytes: int = 1 << 20
    max_json_depth: int = 32
    max_tokens_cap: int = 4096
    max_tokens_policy: str = "clamp"        # clamp | reject
    max_messages: int = 256
    max_content_chars: int = 400_000
    max_concurrency: int = 64
    max_concurrency_per_client: int = 8
    max_clients: int = 50_000
    trust_forwarded_for: bool = False
    exempt_paths: Tuple[str, ...] = ("/health",)


class TokenBucket:
    """Thread-safe keyed token buckets with LRU eviction (bounded memory)."""

    def __init__(self, rate: float, burst: int, max_keys: int = 50_000, clock: Callable[[], float] = time.monotonic):
        self.rate, self.burst, self.max_keys, self.clock = float(rate), float(burst), max_keys, clock
        self._b: "OrderedDict[str, Tuple[float, float]]" = OrderedDict()
        self._lock = threading.Lock()

    def take(self, key: str, cost: float = 1.0) -> Tuple[bool, float]:
        """Returns (allowed, retry_after_seconds)."""
        now = self.clock()
        with self._lock:
            tokens, last = self._b.pop(key, (self.burst, now))
            tokens = min(self.burst, tokens + (now - last) * self.rate)
            ok = tokens >= cost
            if ok:
                tokens -= cost
            self._b[key] = (tokens, now)
            if len(self._b) > self.max_keys:
                self._b.popitem(last=False)
            return ok, 0.0 if ok else (cost - tokens) / self.rate

    def __len__(self) -> int:
        return len(self._b)


def json_depth(raw: bytes, limit: int) -> int:
    """Max nesting depth of a JSON document, scanning bytes (string-aware); stops early once `limit` is exceeded."""
    depth = best = 0
    in_str = esc = False
    for c in raw:
        if in_str:
            if esc:
                esc = False
            elif c == 0x5C:
                esc = True
            elif c == 0x22:
                in_str = False
        elif c == 0x22:
            in_str = True
        elif c in (0x5B, 0x7B):
            depth += 1
            if depth > best:
                best = depth
                if best > limit:
                    return best
        elif c in (0x5D, 0x7D):
            depth -= 1
    return best


class _Reject(Exception):
    def __init__(self, status: int, msg: str, headers: Optional[Dict[str, str]] = None):
        super().__init__(msg)
        self.status, self.msg, self.headers = status, msg, headers or {}


class APIGuard:
    """ASGI middleware. Usage: `app = APIGuard(create_app(registry), GuardConfig(...))`."""

    def __init__(self, app, cfg: Optional[GuardConfig] = None, clock: Callable[[], float] = time.monotonic):
        self.app, self.cfg = app, cfg or GuardConfig()
        self.ip_buckets = TokenBucket(self.cfg.rate_per_s, self.cfg.burst, self.cfg.max_clients, clock)
        self.key_buckets = TokenBucket(self.cfg.key_rate_per_s, self.cfg.key_burst, self.cfg.max_clients, clock)
        self.inflight = 0
        self.per_client: Dict[str, int] = {}
        self.stats: Dict[str, int] = {}

    def _count(self, k: str) -> None:
        self.stats[k] = self.stats.get(k, 0) + 1

    def _client(self, scope) -> Tuple[str, Optional[str]]:
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope.get("headers", [])}
        ip = scope.get("client")[0] if scope.get("client") else "unknown"
        if self.cfg.trust_forwarded_for and headers.get("x-forwarded-for"):
            ip = headers["x-forwarded-for"].split(",")[0].strip()
        key = headers.get("x-vincent-key") or ""
        auth = headers.get("authorization", "")
        if not key and auth.lower().startswith("bearer "):
            key = auth[7:].strip()
        return ip, (hashlib.sha256(key.encode()).hexdigest()[:16] if key else None)

    async def _send_error(self, send, status: int, msg: str, headers: Dict[str, str]) -> None:
        body = json.dumps({"error": {"message": msg, "type": "rate_limit" if status == 429 else "invalid_request", "code": status}}).encode()
        hs = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        hs += [(k.encode(), v.encode()) for k, v in headers.items()]
        await send({"type": "http.response.start", "status": status, "headers": hs})
        await send({"type": "http.response.body", "body": body})

    async def _read_body(self, scope, receive) -> bytes:
        cl = dict(scope.get("headers", [])).get(b"content-length")
        if cl is not None:
            try:
                n = int(cl)
            except ValueError:
                raise _Reject(400, "invalid Content-Length")
            if n > self.cfg.max_body_bytes:
                raise _Reject(413, f"request body exceeds {self.cfg.max_body_bytes} bytes")
        chunks, size = [], 0
        while True:
            msg = await receive()
            if msg["type"] == "http.disconnect":
                raise _Reject(400, "client disconnected")
            b = msg.get("body", b"")
            size += len(b)
            if size > self.cfg.max_body_bytes:
                raise _Reject(413, f"request body exceeds {self.cfg.max_body_bytes} bytes")
            chunks.append(b)
            if not msg.get("more_body"):
                return b"".join(chunks)

    def _check_json(self, raw: bytes, path: str) -> bytes:
        if not raw:
            return raw
        d = json_depth(raw, self.cfg.max_json_depth)
        if d > self.cfg.max_json_depth:
            raise _Reject(400, f"JSON nesting depth exceeds {self.cfg.max_json_depth}")
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise _Reject(400, "body is not valid JSON")
        if not (isinstance(body, dict) and path.endswith("/chat/completions")):
            return raw
        changed = False
        msgs = body.get("messages")
        if isinstance(msgs, list):
            if len(msgs) > self.cfg.max_messages:
                raise _Reject(400, f"too many messages (max {self.cfg.max_messages})")
            chars = sum(len(json.dumps(m.get("content", ""))) if isinstance(m, dict) else len(str(m)) for m in msgs)
            if chars > self.cfg.max_content_chars:
                raise _Reject(400, f"message content exceeds {self.cfg.max_content_chars} characters")
        mt = body.get("max_tokens", body.get("max_completion_tokens"))
        if mt is not None:
            if isinstance(mt, bool) or not isinstance(mt, int) or mt < 1:
                raise _Reject(400, "max_tokens must be a positive integer")
            if mt > self.cfg.max_tokens_cap:
                if self.cfg.max_tokens_policy == "reject":
                    raise _Reject(400, f"max_tokens exceeds cap {self.cfg.max_tokens_cap}")
                body["max_tokens"] = self.cfg.max_tokens_cap
                body.pop("max_completion_tokens", None)
                changed = True
                self._count("max_tokens_clamped")
        return json.dumps(body).encode() if changed else raw

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path", "") in self.cfg.exempt_paths:
            return await self.app(scope, receive, send)
        ip, key = self._client(scope)
        try:
            ok, wait = self.ip_buckets.take("ip:" + ip)
            if ok and key:
                ok, wait = self.key_buckets.take("key:" + key)
            if not ok:
                raise _Reject(429, "rate limit exceeded", {"retry-after": str(max(1, math.ceil(wait)))})
            if self.inflight >= self.cfg.max_concurrency:
                raise _Reject(503, "server busy", {"retry-after": "1"})
            if self.per_client.get(ip, 0) >= self.cfg.max_concurrency_per_client:
                raise _Reject(429, "too many concurrent requests from this client", {"retry-after": "1"})
        except _Reject as r:
            self._count(f"rejected_{r.status}")
            return await self._send_error(send, r.status, r.msg, r.headers)
        self.inflight += 1
        self.per_client[ip] = self.per_client.get(ip, 0) + 1
        try:
            if scope.get("method") in ("POST", "PUT", "PATCH"):
                try:
                    raw = self._check_json(await self._read_body(scope, receive), scope.get("path", ""))
                except _Reject as r:
                    self._count(f"rejected_{r.status}")
                    return await self._send_error(send, r.status, r.msg, r.headers)
                sent = False

                async def replay():
                    nonlocal sent
                    if sent:
                        return await receive()
                    sent = True
                    return {"type": "http.request", "body": raw, "more_body": False}
                headers = [(k, v) for k, v in scope.get("headers", []) if k.lower() != b"content-length"]
                headers.append((b"content-length", str(len(raw)).encode()))
                scope = dict(scope, headers=headers)
                self._count("forwarded")
                return await self.app(scope, replay, send)
            self._count("forwarded")
            return await self.app(scope, receive, send)
        finally:
            self.inflight -= 1
            n = self.per_client.get(ip, 1) - 1
            if n <= 0:
                self.per_client.pop(ip, None)
            else:
                self.per_client[ip] = n


def secure_app(app, cfg: Optional[GuardConfig] = None) -> APIGuard:
    return APIGuard(app, cfg)


def secure_app_from_env() -> APIGuard:
    """uvicorn "vincent.security.api_guard:secure_app_from_env" --factory  (drop-in for vincent.serve.app:app_from_env)."""
    import os
    from ..serve.app import app_from_env
    cfg = GuardConfig(rate_per_s=float(os.environ.get("VINCENT_RATE_PER_S", 5)), burst=int(os.environ.get("VINCENT_BURST", 20)),
                      max_tokens_cap=int(os.environ.get("VINCENT_MAX_TOKENS_CAP", 4096)),
                      max_concurrency=int(os.environ.get("VINCENT_MAX_CONCURRENCY", 64)))
    return APIGuard(app_from_env(), cfg)
