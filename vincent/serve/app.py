"""Standalone OpenAI-compatible Vincent API (no external LLM API needed once local weights are registered).

Endpoints: GET /health, GET /v1/models, GET /v1/models/{id}, POST /v1/chat/completions (stream=true -> real incremental SSE).
Extensions: `reasoning_effort` in {none, low, medium, high, auto, early_stop} (non-streaming; drives adaptive self-consistency/verification via
vincent.engine); `stop`; accurate `usage`; response `model` echoes the resolved `name@version`.
Auth: fail-closed (see auth.py). Quotas (opt-in, VINCENT_CHAT_QUOTAS=1): chat completions share the per-key ledger of the
agent API (usage.py; VINCENT_AGENT_USAGE_DB makes it persistent): the worst case (prompt bytes + max_tokens) is reserved
atomically before generation (429 when it would exceed the token/byte quota) and settled to actual usage afterwards. Run: uvicorn "vincent.serve.app:app_from_env" --factory --host 0.0.0.0 --port 8080
"""
from __future__ import annotations

import json
import os
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from ..code_checks import check_reply, load_contract
from ..engine.engine import IntelligenceEngine
from .auth import require_key
from .backends import apply_stop
from .registry import ModelRegistry, RegistryError


class ChatReq(BaseModel):
    model: str = "vincent-1"
    messages: List[Dict[str, Any]]
    stream: bool = False
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7
    stop: Optional[List[str]] | Optional[str] = None
    reasoning_effort: Optional[str] = None
    model_config = {"extra": "allow"}


def _flatten(content: Any) -> str:
    if isinstance(content, list):
        return "".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content)
    return str(content or "")


def _chat_quotas() -> bool:
    return os.environ.get("VINCENT_CHAT_QUOTAS", "").strip().lower() in ("1", "true", "yes")


def create_app(registry: ModelRegistry) -> FastAPI:
    app = FastAPI(title="Vincent", version="2.0.0")

    @app.get("/health")
    def health():
        return {"status": "ok", "models": registry.ids()}

    @app.get("/v1/models", dependencies=[Depends(require_key)])
    def models():
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "vincent"} for i in registry.ids()]}

    @app.get("/v1/models/{model_id:path}", dependencies=[Depends(require_key)])
    def model(model_id: str):
        try:
            rid, _, meta = registry.get(model_id)
        except RegistryError as e:
            raise HTTPException(404, str(e))
        return {"id": rid, "object": "model", "owned_by": "vincent", "metadata": {k: v for k, v in meta.items() if k in ("base", "eval", "promoted", "notes")}}

    from .agent_api import agent_key, mount_agent
    from .usage import QuotaExceeded

    @app.post("/v1/chat/completions")
    def chat(req: ChatReq, kid: str = Depends(agent_key)):
        msgs = [{"role": m.get("role", "user"), "content": _flatten(m.get("content"))} for m in req.messages if isinstance(m, dict)]
        if not msgs or msgs[-1]["role"] != "user" or not msgs[-1]["content"].strip():
            raise HTTPException(400, "last message must be a non-empty user message")
        effort = req.reasoning_effort or "none"
        if effort not in ("none", "low", "medium", "high", "auto", "early_stop"):
            raise HTTPException(400, "reasoning_effort must be one of none|low|medium|high|auto|early_stop")
        try:
            rid, backend, _ = registry.get(req.model)
        except RegistryError as e:
            raise HTTPException(404, str(e))
        stop = [item for item in ([req.stop] if isinstance(req.stop, str) else req.stop or []) if item]
        mt, temp = req.max_tokens or 512, 0.7 if req.temperature is None else req.temperature
        cid, created = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time())
        pt = sum(backend.count_tokens(m["content"]) for m in msgs)
        ledger = app.state.agent.ledger if _chat_quotas() else None
        pbytes = sum(len(m["content"].encode()) for m in msgs)
        reserved = (pbytes + mt, pbytes + 4 * mt)
        if ledger is not None:
            try:
                ledger.reserve(kid, *reserved)
            except QuotaExceeded as e:
                raise HTTPException(429, str(e))

        def settle(prompt_tokens, completion_tokens, text):
            if ledger is not None:
                ledger.settle(kid, *reserved, prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                              prompt_bytes=pbytes, completion_bytes=len(text.encode()))

        def chunk(delta, finish=None, usage=None):
            d = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": rid,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
            if usage:
                d["usage"] = usage
            return "data: " + json.dumps(d) + "\n\n"

        if req.stream:
            def gen():
                yield chunk({"role": "assistant", "content": ""})
                hold = (max(len(x) for x in stop if x) - 1) if stop else 0     # a stop string may span two pieces
                buf, emitted, stopped = "", 0, False
                for piece in backend.stream(msgs, mt, temp, stop):
                    buf += piece
                    cut, hit = apply_stop(buf, stop)
                    if hit:
                        buf, stopped = cut, True
                        if len(cut) > emitted:
                            yield chunk({"content": cut[emitted:]})
                            emitted = len(cut)
                        break
                    safe = len(buf) - hold
                    if safe > emitted:
                        yield chunk({"content": buf[emitted:safe]})
                        emitted = safe
                if not stopped and len(buf) > emitted:
                    yield chunk({"content": buf[emitted:]})
                ct = backend.count_tokens(buf)
                settle(pt, ct, buf)
                yield chunk({}, "stop" if stopped or ct < mt else "length", {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct})
                yield "data: [DONE]\n\n"
            return StreamingResponse(gen(), media_type="text/event-stream")

        if effort != "none":
            eng = IntelligenceEngine(backend, verifier=backend)
            r = eng.solve(msgs[-1]["content"], effort=effort, system="\n".join(m["content"] for m in msgs if m["role"] == "system"))
            text, usage = r.text, {"prompt_tokens": pt, "completion_tokens": max(0, r.tokens - pt), "total_tokens": r.tokens}
            extra = {"vincent": {"effort": r.effort, "calls": r.calls, "confidence": round(r.confidence, 4), "verified": r.verified}}
        else:
            g = backend.generate(msgs, mt, temp, stop)
            text, usage, extra = g["text"], {"prompt_tokens": g["prompt_tokens"], "completion_tokens": g["completion_tokens"],
                                              "total_tokens": g["prompt_tokens"] + g["completion_tokens"]}, {}
        settle(usage["prompt_tokens"], usage["completion_tokens"], text)
        contract = load_contract(msgs[-1]["content"])
        if contract is not None:
            checked = check_reply(text, contract, 5)
            extra.setdefault("vincent", {}).update(
                verified=checked.status == "passed",
                verification={"status": checked.status, "detail": checked.detail, "suite": checked.suite},
            )
        return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": rid,
                             "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                             "usage": usage, **extra})

    mount_agent(app, registry)              # opt-in: every route answers 404 unless VINCENT_AGENT_ENABLED=1
    return app


def app_from_env() -> FastAPI:
    path = os.environ.get("VINCENT_MODELS_FILE", "models.yaml")
    return create_app(ModelRegistry.from_file(path))
