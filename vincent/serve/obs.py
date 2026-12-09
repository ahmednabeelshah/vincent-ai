"""Observability for the serving app: request ids, structured JSON logs, Prometheus text metrics, diagnostics.

  RequestContext   pure ASGI middleware: accepts a sane client `X-Request-ID` (else generates one), echoes it on every
                   response, exposes it to log records, records latency / status per route and writes one JSON access
                   line per request (no headers, bodies, keys or prompts are ever logged)
  JsonFormatter    `logging` formatter emitting one JSON object per record with the current request id; secrets that
                   look like bearer tokens / sk- keys are redacted from messages as a last line of defence
  Metrics          counters, gauges and fixed-bucket histograms rendered in the Prometheus text format (GET /metrics)
Enable JSON logs with VINCENT_JSON_LOGS=1 (app_from_env).
"""
from __future__ import annotations

import contextvars
import json
import logging
import re
import threading
import time
import uuid
from typing import Callable, Dict, Iterable, Optional, Tuple

request_id: contextvars.ContextVar[str] = contextvars.ContextVar("vincent_request_id", default="-")
_RID = re.compile(r"[A-Za-z0-9._:-]{1,64}")
_SECRET = re.compile(r"(?i)(bearer\s+)[^\s\"']+|sk-[A-Za-z0-9_\-]{6,}|(api[_-]?key[\"'=: ]+)[^\s\"',]+")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0)
ROUTES = ("/v1/chat/completions", "/v1/models", "/health", "/metrics", "/admin/registry", "/admin/registry/reload",
          "/admin/registry/rollback")


def redact(text: str) -> str:
    return _SECRET.sub(lambda m: (m.group(1) or m.group(2) or "") + "[REDACTED]", text)


def _route(path: str) -> str:
    if path in ROUTES:
        return path
    if path.startswith("/v1/models/"):
        return "/v1/models/{id}"
    if path.startswith("/v1/agent"):
        return "/v1/agent"
    return "other"                                     # bounded label cardinality


def _labels(labels: Tuple[Tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    esc = lambda v: str(v).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')  # noqa: E731
    return "{" + ",".join(f'{k}="{esc(v)}"' for k, v in labels) + "}"


class Metrics:
    def __init__(self):
        self._lock = threading.Lock()
        self._counters: Dict[Tuple[str, tuple], float] = {}
        self._hist: Dict[Tuple[str, tuple], list] = {}
        self._gauges: Dict[str, Callable[[], float]] = {}
        self._help: Dict[str, Tuple[str, str]] = {}

    def _describe(self, name: str, kind: str, help_: str) -> None:
        self._help.setdefault(name, (kind, help_))

    def inc(self, name: str, value: float = 1.0, help_: str = "", **labels) -> None:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._describe(name, "counter", help_)
            self._counters[key] = self._counters.get(key, 0.0) + value

    def observe(self, name: str, value: float, help_: str = "", buckets: Iterable[float] = LATENCY_BUCKETS, **labels):
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            self._describe(name, "histogram", help_)
            h = self._hist.get(key)
            if h is None:
                b = tuple(buckets)
                h = self._hist[key] = [b, [0] * len(b), 0, 0.0]
            for i, le in enumerate(h[0]):
                if value <= le:
                    h[1][i] += 1
            h[2] += 1
            h[3] += value

    def gauge(self, name: str, fn: Callable[[], float], help_: str = "") -> None:
        with self._lock:
            self._describe(name, "gauge", help_)
            self._gauges[name] = fn

    def counter_value(self, name: str, **labels) -> float:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            return self._counters.get(key, 0.0)

    def histogram(self, name: str, **labels) -> Optional[Dict[str, float]]:
        key = (name, tuple(sorted((k, str(v)) for k, v in labels.items())))
        with self._lock:
            h = self._hist.get(key)
            return None if h is None else {"count": h[2], "sum": h[3], "buckets": dict(zip(h[0], h[1]))}

    def render(self) -> str:
        out = []
        with self._lock:
            counters, hist, gauges, help_ = dict(self._counters), {k: [v[0], list(v[1]), v[2], v[3]] for k, v in self._hist.items()}, dict(self._gauges), dict(self._help)
        seen = set()

        def head(name):
            if name not in seen:
                seen.add(name)
                kind, h = help_.get(name, ("untyped", ""))
                out.append(f"# HELP {name} {h or name}")
                out.append(f"# TYPE {name} {kind}")
        for (name, labels), v in sorted(counters.items()):
            head(name)
            out.append(f"{name}{_labels(labels)} {v:g}")
        for (name, labels), (b, counts, n, total) in sorted(hist.items(), key=lambda kv: kv[0]):
            head(name)
            for le, c in zip(b, counts):
                out.append(f"{name}_bucket{_labels(labels + (('le', f'{le:g}'),))} {c}")
            out.append(f"{name}_bucket{_labels(labels + (('le', '+Inf'),))} {n}")
            out.append(f"{name}_sum{_labels(labels)} {total:.6f}")
            out.append(f"{name}_count{_labels(labels)} {n}")
        for name, fn in sorted(gauges.items()):
            head(name)
            try:
                out.append(f"{name} {float(fn()):g}")
            except Exception:  # noqa: BLE001
                out.append(f"{name} NaN")
        return "\n".join(out) + "\n"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": round(record.created, 3), "level": record.levelname.lower(), "logger": record.name,
             "request_id": getattr(record, "request_id", None) or request_id.get(),
             "msg": redact(record.getMessage())}
        for k in ("event", "method", "route", "status", "latency_ms", "model", "prompt_tokens", "completion_tokens",
                  "error_code", "generation"):
            if hasattr(record, k):
                d[k] = getattr(record, k)
        if record.exc_info and record.exc_info[0] is not None:
            d["exc_type"] = record.exc_info[0].__name__         # type only: tracebacks may carry paths/secrets
        return json.dumps(d, default=str)


def configure_json_logging(level: int = logging.INFO) -> None:
    root = logging.getLogger("vincent")
    if any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        return
    h = logging.StreamHandler()
    h.setFormatter(JsonFormatter())
    root.addHandler(h)
    root.setLevel(level)
    root.propagate = False


access = logging.getLogger("vincent.access")


class RequestContext:
    """Pure ASGI middleware (see module doc)."""

    def __init__(self, app, metrics: Metrics):
        self.app, self.metrics = app, metrics

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = None
        for k, v in scope.get("headers", []):
            if k == b"x-request-id":
                cand = v.decode("latin-1")
                rid = cand if _RID.fullmatch(cand) else None
        rid = rid or uuid.uuid4().hex
        token = request_id.set(rid)
        scope.setdefault("state", {})["request_id"] = rid
        route, status, t0 = _route(scope.get("path", "")), [500], time.perf_counter()

        async def send_wrapped(msg):
            if msg["type"] == "http.response.start":
                status[0] = msg["status"]
                msg["headers"] = list(msg.get("headers", [])) + [(b"x-request-id", rid.encode())]
            await send(msg)
        try:
            await self.app(scope, receive, send_wrapped)
        finally:
            dt = time.perf_counter() - t0
            self.metrics.inc("vincent_http_requests_total", help_="HTTP requests by route and status",
                             route=route, status=status[0])
            self.metrics.observe("vincent_http_request_duration_seconds", dt,
                                 help_="Wall time until the response (stream included) completed", route=route)
            access.info("request", extra={"event": "request", "method": scope.get("method"), "route": route,
                                          "status": status[0], "latency_ms": round(dt * 1000, 2), "request_id": rid})
            request_id.reset(token)
