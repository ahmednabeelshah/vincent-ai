"""Vincent stateless cloud API (FastAPI) for Vercel."""
from collections import OrderedDict
from threading import Lock

import hmac
import json
import os
import sys
import time
import uuid
from pathlib import Path
from typing import Any, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import Depends, FastAPI, Header, HTTPException, Request  # noqa: E402
from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

import memory_store  # noqa: E402
import native_runtime  # noqa: E402
import orchestrator  # noqa: E402

app = FastAPI(title="Vincent", version="1.0.0")
class BoundedRequestBody:
    """Bound unauthenticated JSON parsing, including chunked uploads."""

    def __init__(self, app, limit=512 * 1024):
        self.app = app
        self.limit = limit

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["method"] not in {"POST", "PUT", "PATCH"}:
            await self.app(scope, receive, send)
            return
        body = bytearray()
        while True:
            part = await receive()
            if part["type"] != "http.request":
                return
            chunk = part.get("body", b"")
            if len(body) + len(chunk) > self.limit:
                await JSONResponse({"detail": "Request body exceeds byte limit"}, status_code=413)(scope, receive, send)
                return
            body.extend(chunk)
            if not part.get("more_body"):
                break

        async def buffered_receive():
            nonlocal body
            if body is not None:
                payload, body = bytes(body), None
                return {"type": "http.request", "body": payload, "more_body": False}
            return await receive()

        await self.app(scope, buffered_receive, send)


app.add_middleware(BoundedRequestBody)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # web, mobile and chrome-extension:// origins
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=86400,
)


_FAILS = OrderedDict()
_FAIL_LOCK = Lock()
_FAIL_LIMIT, _FAIL_WINDOW, _FAIL_CLIENTS = 10, 60.0, 4096


def auth_configured() -> bool:
    return bool(os.environ.get("VINCENT_API_KEY"))


def anonymous_allowed() -> bool:
    """Explicit opt-in only (local development). The API is fail-closed by default."""
    return os.environ.get("VINCENT_ALLOW_ANONYMOUS", "").strip().lower() in ("1", "true", "yes")


def require_key(
    request: Request = None,
    x_vincent_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
) -> None:
    """Fail-closed authentication. Without VINCENT_API_KEY the API refuses to serve (503) unless
    VINCENT_ALLOW_ANONYMOUS=1 is set explicitly: an unset key must never expose paid upstream tokens."""
    expected = os.environ.get("VINCENT_API_KEY")
    if not expected:
        if anonymous_allowed():
            return
        raise HTTPException(status_code=503, detail="Server auth not configured: set VINCENT_API_KEY "
                            "(or VINCENT_ALLOW_ANONYMOUS=1 for local development only)")
    client = (request.client.host if request is not None and request.client else "unknown")
    supplied = x_vincent_key or ""
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    valid = len(supplied) <= 4096 and hmac.compare_digest(supplied.encode(), expected.encode())
    with _FAIL_LOCK:
        now = time.monotonic()
        while _FAILS and now - next(iter(_FAILS.values()))[1] > _FAIL_WINDOW:
            _FAILS.popitem(last=False)
        cnt, start = _FAILS.get(client, (0, now))
        if cnt >= _FAIL_LIMIT:
            raise HTTPException(status_code=429, detail="Too many failed authentication attempts")
        if not valid:
            if client not in _FAILS and len(_FAILS) >= _FAIL_CLIENTS:
                raise HTTPException(status_code=429, detail="Authentication capacity exceeded")
            _FAILS[client] = (cnt + 1, start)
            raise HTTPException(status_code=401, detail="Invalid or missing API key")
        _FAILS.pop(client, None)


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=32000)
    history: List[Any] = Field(default_factory=list)
    model: str = "auto"
    exclude_models: List[str] = Field(default_factory=list)
    verify: bool = False
    frontier_mode: bool = False
    deepen: bool = False
    max_tokens: Optional[int] = Field(default=None, ge=16, le=8192)
    temperature: Optional[float] = Field(default=None, ge=0, le=2)


def _run(**kw):
    try:
        return orchestrator.chat(**kw)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except native_runtime.Busy as e:
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "1"})
    except native_runtime.Unavailable as e:
        raise HTTPException(status_code=502, detail=str(e))
    except orchestrator.ModelError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/health")
def health():
    problem = orchestrator.databricks_config_problem() if os.environ.get("DATABRICKS_TOKEN") else None
    warnings = ([problem] if problem else []) + (
        [] if auth_configured() or anonymous_allowed() else ["VINCENT_API_KEY not set: authenticated endpoints return 503"])
    return {"status": "ok", "name": "Vincent", "backends": len(orchestrator.available_models()) + len(native_runtime.configured_models()),
            **({"warnings": warnings} if warnings else {})}


@app.get("/api/models", dependencies=[Depends(require_key)])
def models():
    native = native_runtime.configured_models()
    avail = set(orchestrator.available_models()).union(native)
    return {
        "auto": True,
        "tasks": orchestrator.TASKS,
        "models": [
            {"id": k, "label": orchestrator.label_for(k), "available": k in avail}
            for k in (*orchestrator.REGISTRY, *native)
        ],
    }


@app.get("/api/runtime", dependencies=[Depends(require_key)])
def runtime_diagnostics():
    # Operational aggregates, with no prompts, completion text, paths or credentials.
    return native_runtime.runtime.diagnostics()


@app.post("/api/chat", dependencies=[Depends(require_key)])
def api_chat(body: ChatIn):
    return _run(
        message=body.message, history=body.history, model=body.model,
        exclude_models=body.exclude_models, verify=body.verify,
        max_tokens=body.max_tokens, temperature=body.temperature, frontier_mode=body.frontier_mode,
        deepen=body.deepen,
    )


class OAIChatIn(BaseModel):
    model: str = "vincent"
    messages: List[Any] = Field(max_length=128)
    stream: bool = False
    max_tokens: Optional[int] = None
    temperature: Optional[float] = None
    verify: bool = False
    frontier_mode: bool = False

    model_config = {"extra": "allow"}


class MemoryIn(BaseModel):
    instruction: str = Field(min_length=8, max_length=32000)
    output: str = Field(min_length=100, max_length=200000)
    intent: str = "manual"
    models_used: List[str] = Field(default_factory=list, max_length=12)


@app.post("/api/memory", dependencies=[Depends(require_key)])
def save_memory(body: MemoryIn):
    """Manually teach Vincent: store an exceptional (instruction, output) pair."""
    res = orchestrator.save_experience(
        body.instruction, orchestrator.scrub_identity(body.output), body.intent[:40],
        [m for m in body.models_used if m in orchestrator.REGISTRY], "manual")
    if not res:
        raise HTTPException(status_code=502, detail="Could not save to memory")
    if auth_configured():
        native_runtime.runtime.remember(body.instruction, orchestrator.scrub_identity(body.output))
    return {"saved": not res["duplicate"], **res}


@app.get("/api/training-data")
def training_data(request: Request, format: str = "alpaca", limit: int = 0,
                  x_vincent_key: Optional[str] = Header(default=None),
                  authorization: Optional[str] = Header(default=None)):
    """Export verified experiences as Alpaca or ShareGPT JSONL for LoRA fine-tuning.
    Requires VINCENT_API_KEY to be configured on the server (private data is never exported openly)."""
    if not os.environ.get("VINCENT_API_KEY"):
        raise HTTPException(status_code=403, detail="Set VINCENT_API_KEY on the server to enable training-data export")
    require_key(request, x_vincent_key, authorization)
    fmt = format.lower()
    if fmt not in ("alpaca", "sharegpt"):
        raise HTTPException(status_code=400, detail="format must be 'alpaca' or 'sharegpt'")
    recs = memory_store.get_store().all()
    if limit > 0:
        recs = recs[-limit:]
    conv = (lambda r: memory_store.to_sharegpt(r, orchestrator.SYSTEM_PROMPT)) if fmt == "sharegpt" else memory_store.to_alpaca
    body = "".join(json.dumps(conv(r), ensure_ascii=False) + "\n" for r in recs)
    return Response(body, media_type="application/x-ndjson", headers={
        "Content-Disposition": f'attachment; filename="vincent_training_{fmt}.jsonl"', "X-Record-Count": str(len(recs))})


@app.get("/v1/models", dependencies=[Depends(require_key)])
def oai_models():
    ids = ["vincent"] + [f"vincent-{k}" for k in (*orchestrator.available_models(), *native_runtime.configured_models())]
    return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "vincent"} for i in ids]}


@app.post("/v1/chat/completions", dependencies=[Depends(require_key)])
def oai_chat(body: OAIChatIn):
    msgs = [m for m in body.messages if isinstance(m, dict)]
    system_parts = [orchestrator.normalize_content(m.get("content")) for m in msgs if m.get("role") == "system"]
    convo = [m for m in msgs if m.get("role") in ("user", "assistant")]
    if not convo or convo[-1].get("role") != "user":
        raise HTTPException(status_code=400, detail="last message must be from the user")
    last = orchestrator.normalize_content(convo[-1].get("content")).strip()
    if not last:
        raise HTTPException(status_code=400, detail="empty user message")
    name = body.model or "vincent"
    key = name[len("vincent-"):] if name.startswith("vincent-") else "auto"
    if key not in orchestrator.REGISTRY and key not in native_runtime.MODELS:
        key = "auto"
    kwargs = dict(message=last, history=convo[:-1], model=key, verify=body.verify,
                  max_tokens=body.max_tokens, temperature=body.temperature, frontier_mode=body.frontier_mode,
                  extra_system="\n".join(p for p in system_parts if p))
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
    if body.stream:
        options = (getattr(body, "model_extra", None) or {}).get("stream_options")
        return _stream_chat(cid, created, kwargs, isinstance(options, dict) and options.get("include_usage") is True)
    res = _run(**kwargs)
    return JSONResponse({
        "id": cid, "object": "chat.completion", "created": created,
        "model": f"vincent-{res['model']}" if res.get("model") in native_runtime.MODELS else "vincent",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": res["reply"]}, "finish_reason": res.get("finish_reason", "stop")}],
        "usage": {k: (res.get("usage") or {}).get(k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
    })


class _ChatStreamingResponse(StreamingResponse):
    def __init__(self, events, stream):
        super().__init__(events, media_type="text/event-stream",
                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        self._native_stream = stream

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            # The primed iterator also needs closing if a disconnect arrives
            # before Starlette starts or finishes consuming the response body.
            if self._native_stream is not None:
                self._native_stream.close()


def _stream_chat(cid, created, kwargs, include_usage):
    model_name = "vincent"

    def select_model(key):
        nonlocal model_name
        model_name = f"vincent-{key}"

    def chunk(delta, finish=None, usage=None):
        return "data: " + json.dumps({
            "id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}] if usage is None else [],
            **({"usage": usage} if usage is not None else {}),
        }) + "\n\n"

    try:
        request = orchestrator.native_request(**kwargs)
        if request is not None:
            stream = native_runtime.runtime.stream(request, on_model=select_model)
            # Resolve cold load and first output while an HTTP status can still be sent.
            first = next(stream)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except native_runtime.Busy as e:
        raise HTTPException(status_code=503, detail=str(e), headers={"Retry-After": "1"})
    except native_runtime.Unavailable as e:
        raise HTTPException(status_code=502, detail=str(e))

    if request is None:
        res = _run(**kwargs)

    def events():
        try:
            yield chunk({"role": "assistant", "content": ""})
            if request is None:
                yield chunk({"content": res["reply"]})
                yield chunk({}, "stop")
            else:
                yield chunk({"content": first})
                for event in stream:
                    if isinstance(event, str):
                        yield chunk({"content": event})
                    else:
                        yield chunk({}, event.finish)
                        if include_usage:
                            usage = {k: event.usage[k] for k in ("prompt_tokens", "completion_tokens", "total_tokens")}
                            yield chunk({}, usage=usage)
        except native_runtime.Unavailable:
            yield 'data: {"error":{"type":"server_error","message":"Native inference interrupted"}}\n\n'
        finally:
            if request is not None:
                stream.close()
        yield "data: [DONE]\n\n"

    return _ChatStreamingResponse(events(), stream if request is not None else None)


@app.get("/", response_class=HTMLResponse)
def index():
    page = ROOT / "web" / "index.html"
    try:
        return HTMLResponse(page.read_text(encoding="utf-8"))
    except OSError:
        return HTMLResponse("<h1>Vincent</h1><p>UI file missing.</p>", status_code=500)
