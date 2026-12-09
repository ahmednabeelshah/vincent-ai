"""Standalone OpenAI-compatible Vincent API (no external LLM API needed once local weights are registered).

Endpoints: GET /health, GET /v1/models, GET /v1/models/{id}, POST /v1/chat/completions (stream=true -> real incremental SSE).
OpenAI compatibility: `messages`, `max_tokens` / `max_completion_tokens`, `temperature` [0, 2], `n` (non-streaming),
`stop` (string or up to 4 strings), `finish_reason` stop|length, `usage`; errors use the OpenAI shape
{"error": {"message", "type", "code"}} (plus the legacy "detail"); validation errors answer 400.
Reasoning (opt-in per request and per deployment): the `vincent` extension object or legacy `reasoning_effort` runs
decomposition, self-consistency with early stopping, operator-verifier-backed selection, self-correction and
agreement-based confidence on ANY registry backend (vincent/serve/reasoning.py). With stream=true the internal work
runs first and the final answer is then streamed. Every internal call is counted in `usage`.
Guard rails (vincent/serve/governor.py): body/prompt/max_tokens/n limits, per-request deadline (504), admission control
(429 + Retry-After), generation stopped on client disconnect, sanitized backend errors (502); model load failures such
as a checkpoint hash mismatch answer 503 and are not cached.
Auth: fail-closed, constant-time compare (http_auth.py). Quotas (opt-in, VINCENT_CHAT_QUOTAS=1): chat completions share
the per-key ledger of the agent API (usage.py; VINCENT_AGENT_USAGE_DB makes it persistent): the worst case of the whole
request (all choices / every internal reasoning call) is reserved atomically before generation (429 when it would
exceed the token/byte quota) and settled to actual usage afterwards, also on timeout, backend error or disconnect.
Scheduling: G.Scheduler (bounded fair per-key queue, priority, 429 when full). Hot reload: POST /admin/registry/reload
(separate VINCENT_ADMIN_KEY) atomically swaps models.yaml; every request holds a registry Lease so in-flight requests
finish on the version they started on. Observability (obs.py): X-Request-ID, JSON logs, GET /metrics.
Run: uvicorn "vincent.serve.app:app_from_env" --factory --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Union

import anyio
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.exceptions import HTTPException

from ..code_checks import check_reply, load_contract
from . import governor as G
from . import reasoning as R
from . import obs
from .auth import require_key
from .backends import apply_stop
from .registry import ModelRegistry, RegistryError, ReloadError

log = logging.getLogger("vincent.serve")
_NEXT_END = object()


class ChatReq(BaseModel):
    model: str = "vincent-1"
    messages: List[Dict[str, Any]]
    stream: bool = False
    max_tokens: Optional[int] = None
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7
    top_p: Optional[float] = None
    n: Optional[int] = 1
    stop: Union[str, List[str], None] = None
    reasoning_effort: Optional[str] = None
    vincent: Optional[Dict[str, Any]] = None
    model_config = {"extra": "allow"}


def _flatten(content: Any) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def _chat_quotas() -> bool:
    return os.environ.get("VINCENT_CHAT_QUOTAS", "").strip().lower() in ("1", "true", "yes")


async def _send_error(send, status, message, code=None):
    raw = json.dumps(G.error_body(status, message, code=code)).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(raw)).encode())]})
    await send({"type": "http.response.body", "body": raw})


class _BodyLimit:
    """Pure ASGI middleware: refuse request bodies over the limit (by Content-Length or as streamed) with 413."""

    def __init__(self, app, limit: int):
        self.app, self.limit = app, limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        for k, v in scope.get("headers", []):
            if k == b"content-length":
                try:
                    too_big = int(v) > self.limit
                except ValueError:
                    too_big = True
                if too_big:
                    return await _send_error(send, 413, "request body too large", "request_too_large")
        if scope.get("method") not in ("POST", "PUT", "PATCH"):
            return await self.app(scope, receive, send)
        chunks, size = [], 0                     # bodies are small (<= limit): buffer, so streamed ones are bounded too
        while True:
            msg = await receive()
            if msg["type"] != "http.request":
                return await self.app(scope, receive, send)
            chunks.append(msg.get("body", b""))
            size += len(chunks[-1])
            if size > self.limit:
                return await _send_error(send, 413, "request body too large", "request_too_large")
            if not msg.get("more_body"):
                break
        body, sent = b"".join(chunks), [False]

        async def replay():
            if not sent[0]:
                sent[0] = True
                return {"type": "http.request", "body": body, "more_body": False}
            return await receive()
        return await self.app(scope, replay, send)


class _GuardedStream(StreamingResponse):
    """StreamingResponse with a single ASGI receive consumer for disconnect detection across all ASGI spec
    versions, guaranteed body_iterator closure, and idempotent cleanup (client disconnect included)."""

    def __init__(self, content, cleanup: Callable[[], None],
                 on_disconnect: Optional[Callable[[], None]] = None, **kw):
        super().__init__(content, **kw)
        self._cleanup = cleanup
        self._on_disconnect = on_disconnect

    async def __call__(self, scope, receive, send):
        # Single receive() consumer: we drive self.stream_response(send) directly instead of delegating to
        # super().__call__, avoiding competing receive() tasks on ASGI <= 2.3 while still observing
        # http.disconnect during long pre-first-chunk work on ASGI >= 2.4.
        async def _watch_disconnect():
            while True:
                try:
                    msg = await receive()
                except OSError:
                    if self._on_disconnect is not None:
                        self._on_disconnect()
                    return
                if msg.get("type") == "http.disconnect":
                    if self._on_disconnect is not None:
                        self._on_disconnect()
                    return

        try:
            async with anyio.create_task_group() as tg:
                async def _run(fn):
                    await fn()
                    tg.cancel_scope.cancel()

                tg.start_soon(_run, lambda: self.stream_response(send))
                await _run(_watch_disconnect)
            if self.background is not None:
                await self.background()
        finally:
            try:
                aclose = getattr(self.body_iterator, "aclose", None)
                if aclose is not None:
                    with anyio.CancelScope(shield=True):
                        await aclose()
            finally:
                self._cleanup()


def _validate(req: ChatReq, lim: G.Limits):
    if not req.messages or len(req.messages) > lim.max_messages:
        raise G.ApiError(400, f"messages must hold 1..{lim.max_messages} items", code="invalid_messages")
    msgs = []
    for m in req.messages:
        if not isinstance(m, dict) or m.get("role", "user") not in ("system", "developer", "user", "assistant", "tool"):
            raise G.ApiError(400, "each message needs a valid role", code="invalid_messages")
        role = "system" if m.get("role") == "developer" else m.get("role", "user")
        msgs.append({"role": role, "content": _flatten(m.get("content"))})
    if msgs[-1]["role"] != "user" or not msgs[-1]["content"].strip():
        raise G.ApiError(400, "last message must be a non-empty user message", code="invalid_messages")
    pbytes = sum(len(m["content"].encode()) for m in msgs)
    if pbytes > lim.max_prompt_bytes:
        raise G.ApiError(413, f"prompt exceeds {lim.max_prompt_bytes} bytes", code="request_too_large")
    mt = req.max_completion_tokens if req.max_completion_tokens is not None else req.max_tokens
    mt = 512 if mt is None else mt
    if not 1 <= mt <= lim.max_tokens_cap:
        raise G.ApiError(400, f"max_tokens must be in [1, {lim.max_tokens_cap}]", code="invalid_max_tokens")
    temp = 0.7 if req.temperature is None else req.temperature
    if not 0.0 <= temp <= 2.0 or (req.top_p is not None and not 0.0 <= req.top_p <= 1.0):
        raise G.ApiError(400, "temperature must be in [0, 2] and top_p in [0, 1]", code="invalid_sampling")
    n = 1 if req.n is None else req.n
    if not 1 <= n <= lim.max_n:
        raise G.ApiError(400, f"n must be in [1, {lim.max_n}]", code="invalid_n")
    if n > 1 and req.stream:
        raise G.ApiError(400, "n > 1 is not supported with stream=true", code="invalid_n")
    stop = [req.stop] if isinstance(req.stop, str) else list(req.stop or [])
    if len(stop) > 4 or any(not isinstance(x, str) or len(x) > 256 for x in stop):
        raise G.ApiError(400, "stop must be a string or up to 4 strings", code="invalid_stop")
    return msgs, pbytes, mt, temp, n, [x for x in stop if x]


def _admin(request: Request) -> str:
    """Admin auth: VINCENT_ADMIN_KEY, distinct from the API key; admin routes answer 404 when it is not configured."""
    import hmac
    expected = os.environ.get("VINCENT_ADMIN_KEY", "")
    if not expected or len(expected) < 16 or expected == os.environ.get("VINCENT_API_KEY", ""):
        raise G.ApiError(404, "Not Found", code="not_found")
    supplied = request.headers.get("x-vincent-admin-key", "")
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        raise G.ApiError(401, "invalid admin key", "authentication_error", "invalid_admin_key")
    return "admin"


def create_app(registry: ModelRegistry, models_file: Optional[str] = None) -> FastAPI:
    lim = G.Limits.from_env()
    app = FastAPI(title="Vincent", version="2.2.0")
    app.state.limits = lim
    app.state.limiter = G.Scheduler(lim.max_concurrency, lim.max_concurrency_per_key, lim.max_queue, lim.queue_timeout_s)
    app.state.registry = registry
    metrics = app.state.metrics = obs.Metrics()
    sched = app.state.limiter
    metrics.gauge("vincent_queue_depth", lambda: sched.queue_depth, "Requests waiting for a slot")
    metrics.gauge("vincent_inflight_requests", lambda: sched.active, "Requests holding a slot")
    metrics.gauge("vincent_registry_generation", lambda: registry.generation, "Successful hot reloads")
    metrics.gauge("vincent_scheduler_rejected_total", lambda: sched.stats["rejected_full"] + sched.stats["rejected_timeout"],
                  "Requests rejected by admission control (429)")

    def _worker_stat(key):
        tot = 0
        for b in list(getattr(registry, "_cache", {}).values()):
            tot += getattr(b, "stats", {}).get(key, 0) if isinstance(getattr(b, "stats", None), dict) else 0
        return tot
    metrics.gauge("vincent_worker_kills", lambda: _worker_stat("killed"), "Generation workers hard-killed (loaded versions)")
    metrics.gauge("vincent_worker_cooperative_stops", lambda: _worker_stat("cooperative_stops"),
                  "Generations stopped cooperatively (loaded versions)")
    app.add_middleware(_BodyLimit, limit=lim.max_body_bytes)
    app.add_middleware(obs.RequestContext, metrics=metrics)

    def count_error(status: int, code: Optional[str]):
        metrics.inc("vincent_errors_total", help_="Error responses by status and code", status=status, code=code or "none")

    @app.exception_handler(G.ApiError)
    async def _api_error(request: Request, exc: G.ApiError):
        count_error(exc.status, exc.code)
        return JSONResponse(G.error_body(exc.status, exc.message, exc.type, exc.code), exc.status, headers=exc.headers)

    @app.exception_handler(HTTPException)
    async def _http_error(request: Request, exc: HTTPException):
        count_error(exc.status_code, None)
        msg = exc.detail if isinstance(exc.detail, str) else json.dumps(exc.detail, default=str)
        return JSONResponse(G.error_body(exc.status_code, msg), exc.status_code, headers=getattr(exc, "headers", None))

    @app.exception_handler(RequestValidationError)
    async def _invalid(request: Request, exc: RequestValidationError):
        if request.url.path != "/v1/chat/completions":          # other routes keep FastAPI's 422 contract
            return JSONResponse({"detail": json.loads(json.dumps(exc.errors(), default=str))}, 422)
        first = (exc.errors() or [{}])[0]
        where = ".".join(str(x) for x in first.get("loc", ()) if x != "body")
        return JSONResponse(G.error_body(400, f"invalid request: {where or 'body'}: {first.get('msg', 'invalid')}"), 400)

    @app.get("/health")
    def health():
        return {"status": "ok", "models": registry.ids()}

    @app.get("/v1/models", dependencies=[Depends(require_key)])
    def models():
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "vincent"} for i in registry.ids()]}

    @app.get("/v1/models/{model_id:path}", dependencies=[Depends(require_key)])
    def model(model_id: str):
        try:
            rid, meta = registry.describe(model_id)
        except RegistryError as e:
            raise G.ApiError(404, str(e), code="model_not_found")
        return {"id": rid, "object": "model", "owned_by": "vincent", "metadata": {k: v for k, v in meta.items() if k in ("base", "eval", "promoted", "notes")}}

    @app.get("/metrics", dependencies=[Depends(require_key)])
    def prometheus():
        from fastapi.responses import PlainTextResponse
        return PlainTextResponse(metrics.render(), media_type="text/plain; version=0.0.4")

    @app.get("/admin/registry", dependencies=[Depends(_admin)])
    def admin_state():
        return {"generation": registry.generation, "loaded": registry.loaded() if hasattr(registry, "loaded") else {},
                "reloads": list(getattr(registry, "reload_log", []))[-20:], "scheduler": dict(sched.stats),
                "queue_depth": sched.queue_depth, "inflight": sched.active}

    def _admin_op(fn):
        try:
            row = fn()
        except ReloadError as e:
            metrics.inc("vincent_registry_reloads_total", help_="Hot reload attempts", outcome="refused")
            raise G.ApiError(409, str(e).strip("'\""), "invalid_request_error", "reload_refused")
        metrics.inc("vincent_registry_reloads_total", help_="Hot reload attempts", outcome="ok")
        return row

    @app.post("/admin/registry/reload", dependencies=[Depends(_admin)])
    def admin_reload():
        path = models_file or os.environ.get("VINCENT_MODELS_FILE")
        if not path:
            raise G.ApiError(409, "no models file configured", code="reload_refused")
        return _admin_op(lambda: registry.reload_file(path, actor="admin-api"))

    @app.post("/admin/registry/rollback", dependencies=[Depends(_admin)])
    def admin_rollback():
        return _admin_op(lambda: registry.rollback_reload(actor="admin-api"))

    from .agent_api import agent_key, mount_agent
    from .usage import QuotaExceeded

    def load(model_id: str):
        try:
            return registry.acquire(model_id)
        except RegistryError as e:
            raise G.ApiError(404, str(e), code="model_not_found")
        except Exception as e:  # noqa: BLE001 - integrity failure, missing weights, bad config: never cached
            log.error("model %s failed to load: %s", model_id[:64], type(e).__name__)
            raise G.ApiError(503, "model version is unavailable (failed to load or integrity check failed)",
                             "service_unavailable", "model_unavailable")

    @app.post("/v1/chat/completions")
    def chat(req: ChatReq, request: Request, kid: str = Depends(agent_key)):
        msgs, pbytes, mt, temp, n, stop = _validate(req, lim)
        try:
            meta = registry.describe(req.model)[1]
        except RegistryError as e:
            raise G.ApiError(404, str(e), code="model_not_found")
        opts = R.parse(req.vincent, req.reasoning_effort, R.deployment(meta))
        if opts is not None and n > 1:
            raise G.ApiError(400, "n > 1 cannot be combined with reasoning", code="invalid_n")
        t_start = time.perf_counter()
        release_slot = sched.acquire(kid, G.priority_for(kid, request.headers.get("x-vincent-priority")))
        metrics.observe("vincent_queue_wait_seconds", time.perf_counter() - t_start, help_="Time waiting for a slot")
        lease_box: List[Any] = []

        def release():
            if lease_box:
                lease_box[0].release()
            release_slot()
        try:
            lease = load(req.model)
            lease_box.append(lease)
            rid, backend, meta = lease.rid, lease.backend, lease.meta
            verifier = R.find_verifier(msgs[-1]["content"], opts, R.deployment(meta)) if opts else None
            try:
                prompt_tokens = sum(backend.count_tokens(m["content"]) for m in msgs)
            except Exception as exc:  # noqa: BLE001 - sanitize backend tokenizer failures before reserving quota
                log.warning("backend %s failed to count prompt tokens: %s",
                            getattr(backend, "name", "?"), type(exc).__name__)
                raise G.ApiError(502, "backend failed to generate a completion",
                                 "backend_error", "backend_error") from None
            ledger = app.state.agent.ledger if _chat_quotas() else None
            pt_bound = max(prompt_tokens, pbytes + 4 * len(msgs))     # tokens never exceed bytes (+ per-message overhead)
            if opts is not None:
                reserved = R.worst_case(opts, pt_bound, pbytes, mt)
            else:
                reserved = (n * (pt_bound + mt), n * (pbytes + 4 * mt))
            if ledger is not None:
                try:
                    ledger.reserve(kid, *reserved)
                except QuotaExceeded as e:
                    raise G.ApiError(429, str(e), "rate_limit_error", "quota_exceeded")
        except BaseException:
            release()
            raise
        settled_lock = threading.Lock()
        settled = [False]

        def settle(prompt_toks, completion_tokens, prompt_bytes, completion_bytes):
            with settled_lock:
                if settled[0]:
                    return
                settled[0] = True
            try:
                if ledger is not None:
                    ledger.settle(kid, *reserved, prompt_tokens=prompt_toks, completion_tokens=completion_tokens,
                                  prompt_bytes=prompt_bytes, completion_bytes=completion_bytes)
            finally:
                metrics.inc("vincent_tokens_total", prompt_toks, help_="Tokens processed", kind="prompt", model=rid)
                metrics.inc("vincent_tokens_total", completion_tokens, help_="Tokens processed", kind="completion", model=rid)
                metrics.observe("vincent_generation_seconds", time.perf_counter() - t_start,
                                help_="Request wall time from admission to settlement", model=rid)
                log.info("completion", extra={"event": "completion", "model": rid, "prompt_tokens": prompt_toks,
                                              "completion_tokens": completion_tokens})

        try:
            call = G.Call(lim.timeout_s)
            cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())

            def chunk(delta, finish=None, usage=None, extra=None):
                d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": rid,
                     "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                if usage:
                    d["usage"] = usage
                if extra:
                    d.update(extra)
                return "data: " + json.dumps(d) + "\n\n"

            def run_reasoning():
                meter = R.Meter(call, backend, reserved[0], reserved[1], stop)
                try:
                    out = R.run(meter, msgs, opts, verifier, mt, temp)
                finally:
                    settle(meter.prompt_tokens, meter.completion_tokens, meter.prompt_bytes, meter.completion_bytes)
                usage = {"prompt_tokens": meter.prompt_tokens, "completion_tokens": meter.completion_tokens,
                         "total_tokens": meter.tokens}
                out["meta"]["usage"] = dict(usage, calls=meter.calls, prompt_bytes=meter.prompt_bytes,
                                            completion_bytes=meter.completion_bytes)
                return out, usage

            if req.stream:
                async def agen():
                    text, it = "", None
                    try:
                        yield chunk({"role": "assistant", "content": ""})
                        if opts is not None:                      # internal work first, then stream the final answer
                            out, usage = await anyio.to_thread.run_sync(run_reasoning)
                            words = out["text"].split(" ")
                            for i, w in enumerate(words):
                                yield chunk({"content": w + (" " if i < len(words) - 1 else "")})
                            yield chunk({}, out["finish_reason"], usage, {"vincent": out["meta"]})
                            yield "data: [DONE]\n\n"
                            return
                        hold = (max(len(x) for x in stop) - 1) if stop else 0     # a stop string may span two pieces
                        emitted, finish = 0, None
                        it = G.pieces(call, backend, msgs, mt, temp, stop)
                        while finish is None:
                            piece = await anyio.to_thread.run_sync(next, it, _NEXT_END)
                            if piece is _NEXT_END:
                                break
                            cut, hit = apply_stop(text + piece, stop)
                            text = G.truncate_tokens(backend, cut, mt)
                            if hit:
                                finish = "stop"
                            elif len(text) < len(cut) or backend.count_tokens(text) >= mt:
                                finish = "length"
                            safe = len(text) if finish else len(text) - hold
                            if safe > emitted:
                                yield chunk({"content": text[emitted:safe]})
                                emitted = safe
                        if len(text) > emitted:
                            yield chunk({"content": text[emitted:]})
                        ct = backend.count_tokens(text) if text else 0
                        finish = finish or ("length" if ct >= mt else "stop")
                        yield chunk({}, finish, {"prompt_tokens": prompt_tokens, "completion_tokens": ct,
                                                 "total_tokens": prompt_tokens + ct})
                        yield "data: [DONE]\n\n"
                    except G.Cancelled:
                        return
                    except (G.DeadlineExceeded, G.BackendFailure, G.ApiError) as exc:
                        if isinstance(exc, G.DeadlineExceeded):
                            status, body = 504, G.error_body(504, "request timed out", code="timeout")
                        elif isinstance(exc, G.BackendFailure):
                            status, body = 502, G.error_body(502, "backend failed to generate a completion", code="backend_error")
                        else:
                            status, body = exc.status, G.error_body(exc.status, exc.message, exc.type, exc.code)
                        count_error(status, body["error"]["code"])
                        yield "data: " + json.dumps(body) + "\n\n"
                        yield "data: [DONE]\n\n"
                    finally:
                        try:
                            call.cancel.set()                        # stop generation: finished, timed out or client gone
                            if it is not None:
                                try:
                                    it.close()
                                except ValueError:                   # still running in a worker thread; the flag stops it
                                    pass
                            if opts is None and it is not None:
                                try:
                                    ct = backend.count_tokens(text) if text else 0
                                except Exception:  # noqa: BLE001
                                    ct = max(1, len(text) // 4) if text else 0
                                settle(prompt_tokens, ct, pbytes, len(text.encode()))
                            else:
                                settle(0, 0, 0, 0)
                        finally:
                            release()

                def stream_cleanup():
                    try:
                        call.cancel.set()
                        settle(0, 0, 0, 0)
                    finally:
                        release()

                return _GuardedStream(agen(), stream_cleanup, on_disconnect=call.cancel.set,
                                      media_type="text/event-stream",
                                      headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        except BaseException:
            try:
                settle(0, 0, 0, 0)
            finally:
                release()
            raise

        try:
            if opts is not None:
                out, usage = run_reasoning()
                choices = [{"index": 0, "message": {"role": "assistant", "content": out["text"]},
                            "finish_reason": out["finish_reason"]}]
                extra: Dict[str, Any] = {"vincent": out["meta"]}
            else:
                choices, ct, cb = [], 0, 0
                try:
                    for i in range(n):
                        g = G.generate(call, backend, msgs, mt, temp, stop)
                        ct, cb = ct + g["completion_tokens"], cb + len(g["text"].encode())
                        choices.append({"index": i, "message": {"role": "assistant", "content": g["text"]},
                                        "finish_reason": g["finish_reason"]})
                finally:
                    k = max(1, len(choices))
                    settle(prompt_tokens * k, ct, pbytes * k, cb)
                usage = {"prompt_tokens": prompt_tokens * n, "completion_tokens": ct, "total_tokens": prompt_tokens * n + ct}
                extra = {}
        except G.DeadlineExceeded:
            raise G.ApiError(504, "request timed out", "timeout_error", "timeout")
        except G.BackendFailure:
            raise G.ApiError(502, "backend failed to generate a completion", "backend_error", "backend_error")
        finally:
            try:
                call.cancel.set()
                settle(0, 0, 0, 0)
            finally:
                release()
        contract = load_contract(msgs[-1]["content"]) if opts is None else None
        if contract is not None:
            checked = check_reply(choices[0]["message"]["content"], contract, 5)
            extra.setdefault("vincent", {}).update(
                verified=checked.status == "passed",
                verification={"status": checked.status, "detail": checked.detail, "suite": checked.suite},
            )
        return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": rid,
                             "choices": choices, "usage": usage, **extra})

    mount_agent(app, registry)              # opt-in: every route answers 404 unless VINCENT_AGENT_ENABLED=1
    return app


def app_from_env() -> FastAPI:
    if os.environ.get("VINCENT_JSON_LOGS", "").strip().lower() in ("1", "true", "yes"):
        obs.configure_json_logging()
    path = os.environ.get("VINCENT_MODELS_FILE", "models.yaml")
    return create_app(ModelRegistry.from_file(path), models_file=path)
