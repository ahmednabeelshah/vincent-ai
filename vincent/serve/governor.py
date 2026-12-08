"""Serving guard rails: resource limits, admission control, deadlines, cancellation and OpenAI-style errors.

Env (read when the app is created):
  VINCENT_MAX_BODY_BYTES (1 MiB)       request bodies larger than this answer 413 before JSON parsing
  VINCENT_MAX_PROMPT_BYTES (256 KiB)   total UTF-8 bytes of all message contents (413)
  VINCENT_MAX_MESSAGES (256)           messages per request (400)
  VINCENT_MAX_TOKENS_CAP (4096)        max_tokens above this is rejected (400), not silently clamped
  VINCENT_MAX_N (8)                    choices per request
  VINCENT_REQUEST_TIMEOUT_S (120)      wall-clock deadline per request, internal reasoning calls included (504)
  VINCENT_MAX_CONCURRENCY (16), VINCENT_MAX_CONCURRENCY_PER_KEY (4)
                                       admission control: excess requests answer 429 + Retry-After immediately
                                       (no unbounded queue: a slow backend cannot pile up waiting requests)

Generation always runs in a worker thread that feeds a bounded queue; the request side pulls with a deadline and a
cancel flag. On timeout or client disconnect the flag is set, the worker closes the backend generator (backends
release resources in `finally`; TransformersBackend's StoppingCriteria watches the same flag), so generation stops
within one piece. A backend blocked inside a single call cannot be pre-empted from Python; it is abandoned (daemon
thread) and its output discarded.
"""
from __future__ import annotations

import inspect
import logging
import os
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional

from .backends import BackendBase, apply_stop

log = logging.getLogger("vincent.serve")


def _num(name: str, default, cast=int):
    try:
        v = cast(os.environ.get(name, default))
        return v if v > 0 else default
    except (TypeError, ValueError):
        return default


@dataclass
class Limits:
    max_body_bytes: int = 1 << 20
    max_prompt_bytes: int = 256 << 10
    max_messages: int = 256
    max_tokens_cap: int = 4096
    max_n: int = 8
    timeout_s: float = 120.0
    max_concurrency: int = 16
    max_concurrency_per_key: int = 4

    @classmethod
    def from_env(cls) -> "Limits":
        return cls(_num("VINCENT_MAX_BODY_BYTES", 1 << 20), _num("VINCENT_MAX_PROMPT_BYTES", 256 << 10),
                   _num("VINCENT_MAX_MESSAGES", 256), _num("VINCENT_MAX_TOKENS_CAP", 4096), _num("VINCENT_MAX_N", 8),
                   _num("VINCENT_REQUEST_TIMEOUT_S", 120.0, float), _num("VINCENT_MAX_CONCURRENCY", 16),
                   _num("VINCENT_MAX_CONCURRENCY_PER_KEY", 4))


class ApiError(Exception):
    """An error rendered in the OpenAI shape: {"error": {"message", "type", "code"}} (+ legacy "detail")."""

    def __init__(self, status: int, message: str, type_: str = "invalid_request_error", code: Optional[str] = None,
                 headers: Optional[Dict[str, str]] = None):
        super().__init__(message)
        self.status, self.message, self.type, self.code, self.headers = status, message, type_, code, headers


ERROR_TYPES = {400: "invalid_request_error", 401: "authentication_error", 403: "permission_error",
               404: "invalid_request_error", 413: "invalid_request_error", 422: "invalid_request_error",
               429: "rate_limit_error", 502: "backend_error", 503: "service_unavailable", 504: "timeout_error"}


def error_body(status: int, message: str, type_: Optional[str] = None, code: Optional[str] = None) -> Dict[str, Any]:
    return {"error": {"message": message, "type": type_ or ERROR_TYPES.get(status, "server_error"), "param": None,
                      "code": code}, "detail": message}


class DeadlineExceeded(Exception):
    pass


class Cancelled(Exception):
    pass


class BackendFailure(Exception):
    pass


class Limiter:
    """Non-blocking admission control (global + per key)."""

    def __init__(self, total: int, per_key: int):
        self.total, self.per_key = total, per_key
        self.active = 0
        self._by_key: Dict[str, int] = {}
        self._lock = threading.Lock()

    def acquire(self, kid: str) -> Callable[[], None]:
        with self._lock:
            if self.active >= self.total or self._by_key.get(kid, 0) >= self.per_key:
                raise ApiError(429, "Too many concurrent requests; retry later", "rate_limit_error", "concurrency_limit",
                               {"Retry-After": "1"})
            self.active += 1
            self._by_key[kid] = self._by_key.get(kid, 0) + 1
        done = [False]

        def release():
            with self._lock:
                if done[0]:
                    return
                done[0] = True
                self.active -= 1
                n = self._by_key.get(kid, 1) - 1
                if n:
                    self._by_key[kid] = n
                else:
                    self._by_key.pop(kid, None)
        return release


_END = object()


class Call:
    """Context of one request: deadline + cancel flag shared by every backend call it makes."""

    def __init__(self, timeout_s: float):
        self.deadline = time.monotonic() + timeout_s
        self.cancel = threading.Event()

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def check(self) -> None:
        if self.cancel.is_set():
            raise Cancelled()
        if self.remaining() <= 0:
            self.cancel.set()
            raise DeadlineExceeded()


def _sanitize(exc: BaseException) -> str:
    return type(exc).__name__          # never echo backend messages: they may carry URLs, paths or credentials


def _accepts_cancel(backend) -> bool:
    try:
        return "cancel" in inspect.signature(backend.stream).parameters
    except (TypeError, ValueError):
        return False


def pieces(call: Call, backend: BackendBase, messages, max_tokens: int, temperature: float, stop) -> Iterator[str]:
    """Stream text pieces from `backend` under the call's deadline and cancel flag (see module doc).

    Closing this generator (consumer done early), a timeout or a cancelled call stops the worker."""
    call.check()
    q: "queue.Queue" = queue.Queue(maxsize=256)
    local = threading.Event()                    # this generation only; the call's flag stops every generation
    to_backend = threading.Event()               # handed to the backend: whatever it does with it cannot stall us

    def stopped() -> bool:
        return local.is_set() or call.cancel.is_set()

    def put(item) -> bool:
        while not stopped():
            try:
                q.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        return False

    def worker():
        gen = None
        try:
            kw = {"cancel": to_backend} if _accepts_cancel(backend) else {}
            gen = backend.stream(messages, max_tokens, temperature, stop, **kw)
            for piece in gen:
                if stopped() or not put(piece):
                    break
            put(_END)
        except BaseException as exc:  # noqa: BLE001 - surfaced to the request thread, sanitized there
            log.warning("backend %s failed: %s", getattr(backend, "name", "?"), _sanitize(exc))
            put(BackendFailure(_sanitize(exc)))
        finally:
            close = getattr(gen, "close", None)
            if close is not None:
                try:
                    close()
                except Exception:  # noqa: BLE001
                    pass

    threading.Thread(target=worker, daemon=True, name="vincent-gen").start()
    try:
        while True:
            call.check()
            try:
                item = q.get(timeout=min(0.05, max(0.001, call.remaining())))
            except queue.Empty:
                continue
            if item is _END:
                return
            if isinstance(item, BackendFailure):
                raise item
            yield item
    finally:
        local.set()
        to_backend.set()


def truncate_tokens(backend: BackendBase, text: str, max_tokens: int) -> str:
    """Longest prefix of `text` with at most max_tokens tokens (binary search over characters)."""
    if backend.count_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if backend.count_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def _custom_generate(backend) -> bool:
    return type(backend).generate is not BackendBase.generate


def generate(call: Call, backend: BackendBase, messages, max_tokens: int, temperature: float,
             stop: Optional[List[str]] = None) -> Dict[str, Any]:
    """One bounded completion: {'text', 'prompt_tokens', 'completion_tokens', 'finish_reason'}."""
    if _custom_generate(backend):       # backend with its own generate (no streaming): run it in a worker thread
        call.check()
        box: Dict[str, Any] = {}

        def run():
            try:
                box["r"] = backend.generate(messages, max_tokens, temperature, stop)
            except BaseException as exc:  # noqa: BLE001
                log.warning("backend %s failed: %s", getattr(backend, "name", "?"), _sanitize(exc))
                box["e"] = BackendFailure(_sanitize(exc))
        t = threading.Thread(target=run, daemon=True, name="vincent-gen")
        t.start()
        while t.is_alive():
            t.join(min(0.05, max(0.001, call.remaining())))
            call.check()
        if "e" in box:
            raise box["e"]
        text, _ = apply_stop(str(box["r"].get("text", "")), stop)
        pt = int(box["r"].get("prompt_tokens") or sum(backend.count_tokens(m["content"]) for m in messages))
    else:
        text, gen = "", pieces(call, backend, messages, max_tokens, temperature, stop)
        hit = False
        try:
            for piece in gen:
                text += piece
                text, hit = apply_stop(text, stop)
                if hit or backend.count_tokens(text) > max_tokens:
                    break
        finally:
            gen.close()
        pt = sum(backend.count_tokens(m["content"]) for m in messages)
    cut = truncate_tokens(backend, text, max_tokens)
    ct = backend.count_tokens(cut) if cut else 0
    length = len(cut) < len(text) or ct >= max_tokens
    return {"text": cut, "prompt_tokens": pt, "completion_tokens": ct, "finish_reason": "length" if length else "stop"}
