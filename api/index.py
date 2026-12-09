"""Vincent stateless cloud API (FastAPI) for Vercel."""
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
from vincent.http_auth import require_key  # noqa: E402

app = FastAPI(title="Vincent", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # web, mobile and chrome-extension:// origins
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=86400,
)

# Read-only advisory feed for Rupaiyya (GET /v1/rupaiyya/advisory). It has its own hash-only app-token auth
# (VINCENT_APP_TOKEN_SHA256, independent of VINCENT_API_KEY / anonymous mode) and an outer middleware that refuses
# browser origins and strips CORS headers on its path, so it must be mounted after the CORS middleware above.
# Guarded: if the quant package cannot be imported the endpoint is simply absent (404) and nothing else changes.
try:
    from vincent.quant.supervision.app_api import mount as _mount_rupaiyya_advisory  # noqa: E402
except ImportError as _e:  # pragma: no cover - exercised only on a broken deployment bundle
    print(f"[vincent] rupaiyya advisory endpoint not mounted: {_e}", file=sys.stderr)
else:
    _mount_rupaiyya_advisory(app)


def auth_configured() -> bool:
    return bool(os.environ.get("VINCENT_API_KEY"))


def anonymous_allowed() -> bool:
    """Explicit opt-in only (local development). The API is fail-closed by default."""
    return os.environ.get("VINCENT_ALLOW_ANONYMOUS", "").strip().lower() in ("1", "true", "yes")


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
    problem = orchestrator.databricks_config_problem() if orchestrator.DBX_CREDS.configured() else None
    warnings = ([problem] if problem else []) + (
        [] if auth_configured() or anonymous_allowed() else ["VINCENT_API_KEY not set: authenticated endpoints return 503"])
    return {"status": "ok", "name": "Vincent", "backends": len(orchestrator.available_models()),
            **({"warnings": warnings} if warnings else {})}


@app.get("/api/diagnostics/providers", dependencies=[Depends(require_key)])
def provider_diagnostics(probe: bool = False):
    """Credential-free provider diagnostics. probe=true runs free Databricks management GETs only
    (never a billed model invocation). Requires a configured VINCENT_API_KEY: refused in anonymous mode."""
    if not auth_configured():
        raise HTTPException(status_code=403, detail="diagnostics require VINCENT_API_KEY")
    from vincent.providers.diagnostics import diagnose
    endpoints = sorted({s["id"] for s in orchestrator.REGISTRY.values() if s["provider"] == "databricks"})
    report = diagnose(os.environ, endpoints, probe=probe)
    report["routing"] = {"available_models": orchestrator.available_models(),
                         "authorization_breaker": orchestrator.AUTH_BREAKER.snapshot()}
    return report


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
    recs = [record for record in memory_store.get_store().all() if memory_store.has_execution_proof(record)]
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
    evidence = {"verified": res["verified"], "verification": res["verification"]}
    cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
    if body.stream:
        def gen():
            def chunk(delta, finish=None):
                return "data: " + json.dumps({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": "vincent",
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    **({"vincent": evidence} if finish else {}),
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
        "vincent": evidence,
    })


@app.get("/", response_class=HTMLResponse)
def index():
    page = ROOT / "web" / "index.html"
    try:
        return HTMLResponse(page.read_text(encoding="utf-8"))
    except OSError:
        return HTMLResponse("<h1>Vincent</h1><p>UI file missing.</p>", status_code=500)
