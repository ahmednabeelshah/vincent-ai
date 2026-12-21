"""Vincent stateless cloud API (FastAPI) for Vercel."""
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
import orchestrator  # noqa: E402

app = FastAPI(title="Vincent", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # web, mobile and chrome-extension:// origins
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=86400,
)


_FAILS: dict = {}          # client -> (count, window_start): throttle brute-force key guessing
_FAIL_LIMIT, _FAIL_WINDOW, _FAIL_MAX_KEYS = 10, 60.0, 4096


def _client_id(request: Optional[Request]) -> str:
    """Throttle key. On Vercel the platform sets x-vercel-forwarded-for / x-forwarded-for itself (a caller cannot
    forge them) and the socket peer is the proxy, so the header is the real client. Everywhere else only the
    socket peer is trusted, because a caller could put anything in a forwarded header (VR-005)."""
    if request is None:
        return "unknown"
    if os.environ.get("VERCEL"):
        fwd = request.headers.get("x-vercel-forwarded-for") or request.headers.get("x-forwarded-for") or ""
        first = fwd.split(",")[0].strip()
        if first:
            return first[:64]
    return request.client.host if request.client else "unknown"


def _prune_fails(now: float) -> None:
    """Bound the table: drop expired windows first, then evict the oldest windows if still at the cap."""
    if len(_FAILS) < _FAIL_MAX_KEYS:
        return
    for k in [k for k, (_, st) in _FAILS.items() if now - st > _FAIL_WINDOW]:
        del _FAILS[k]
    while len(_FAILS) >= _FAIL_MAX_KEYS:
        del _FAILS[min(_FAILS, key=lambda k: _FAILS[k][1])]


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
    client = _client_id(request)
    now = time.monotonic()
    cnt, start = _FAILS.get(client, (0, now))
    if now - start > _FAIL_WINDOW:
        cnt, start = 0, now
    if cnt >= _FAIL_LIMIT:
        raise HTTPException(status_code=429, detail="Too many failed authentication attempts")
    supplied = x_vincent_key or ""
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        if client not in _FAILS:
            _prune_fails(now)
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
    except orchestrator.ModelError as e:
        raise HTTPException(status_code=502, detail=str(e))


@app.get("/health")
def health():
    problem = orchestrator.databricks_config_problem() if os.environ.get("DATABRICKS_TOKEN") else None
    warnings = ([problem] if problem else []) + (
        [] if auth_configured() or anonymous_allowed() else ["VINCENT_API_KEY not set: authenticated endpoints return 503"])
    return {"status": "ok", "name": "Vincent", "backends": len(orchestrator.available_models()),
            **({"warnings": warnings} if warnings else {})}


@app.get("/api/models", dependencies=[Depends(require_key)])
def models():
    avail = set(orchestrator.available_models())
    return {
        "auto": True,
        "tasks": orchestrator.TASKS,
        "models": [
            {"id": k, "label": orchestrator.label_for(k), "available": k in avail}
            for k in orchestrator.REGISTRY
        ],
    }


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
    messages: List[Any]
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
    ids = ["vincent"] + [f"vincent-{k}" for k in orchestrator.available_models()]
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
    if key not in orchestrator.REGISTRY:
        key = "auto"
    res = _run(
        message=last, history=convo[:-1], model=key, verify=body.verify,
        max_tokens=body.max_tokens, temperature=body.temperature, frontier_mode=body.frontier_mode,
        extra_system="\n".join(p for p in system_parts if p),
    )
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
    if body.stream:
        def gen():
            def chunk(delta, finish=None):
                return "data: " + json.dumps({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": "vincent",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }) + "\n\n"
            yield chunk({"role": "assistant", "content": ""})
            yield chunk({"content": res["reply"]})
            yield chunk({}, "stop")
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")
    return JSONResponse({
        "id": cid, "object": "chat.completion", "created": created, "model": "vincent",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": res["reply"]}, "finish_reason": "stop"}],
        "usage": {k: (res.get("usage") or {}).get(k, 0) for k in ("prompt_tokens", "completion_tokens", "total_tokens")},
    })


@app.get("/", response_class=HTMLResponse)
def index():
    page = ROOT / "web" / "index.html"
    try:
        return HTMLResponse(page.read_text(encoding="utf-8"))
    except OSError:
        return HTMLResponse("<h1>Vincent</h1><p>UI file missing.</p>", status_code=500)
