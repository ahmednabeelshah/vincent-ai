"""Read-only HTTP endpoint serving the advisory contract to the Rupaiyya Android app (FastAPI router).

Mount on Vincent's server (not done automatically; ``api/index.py`` is unchanged):

    from vincent.quant.supervision.app_api import router as rupaiyya_router
    app.include_router(rupaiyya_router)

Server-side configuration (never in the app, the repo or URLs):
* ``VINCENT_APP_TOKEN_SHA256`` — hex SHA-256 of the app's bearer token (>= 256-bit random); only the hash lives
  on the server, compared in constant time.
* ``VINCENT_ADVISORY_REPORT`` — path of the latest supervision report JSON (produced server-side by
  ``scripts/supervise_rupaiyya.py``); read-only.

``GET /v1/rupaiyya/advisory`` → 200 payload | 304 (If-None-Match) | 401 | 503 (no report). Every other method on
the path → 405. Responses are ``Cache-Control: private`` and carry ``X-Vincent-Stale``. There is no write route.
"""
from __future__ import annotations

import json
import os
import time
from typing import Optional

from fastapi import APIRouter, Header
from fastapi.responses import JSONResponse, Response

from .contract import build_payload, respond, token_ok

router = APIRouter()
PATH = "/v1/rupaiyya/advisory"


def _payload(now_ms: int):
    path = os.environ.get("VINCENT_ADVISORY_REPORT")
    if not path or not os.path.isfile(path):
        return None
    with open(path, "r", encoding="utf-8") as fh:
        report = json.load(fh)
    return build_payload(report, generated_at_ms=int(os.path.getmtime(path) * 1000))


@router.get(PATH)
def advisory(authorization: Optional[str] = Header(default=None), if_none_match: Optional[str] = Header(default=None)):
    token = authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else None
    if not token_ok(token, os.environ.get("VINCENT_APP_TOKEN_SHA256")):
        return JSONResponse({"error": "unauthorized"}, status_code=401, headers={"WWW-Authenticate": "Bearer", "Cache-Control": "no-store"})
    now_ms = int(time.time() * 1000)
    r = respond(_payload(now_ms), now_ms, if_none_match)
    if r["status"] == 304:
        return Response(status_code=304, headers=r["headers"])
    return JSONResponse(r["body"], status_code=r["status"], headers=r["headers"])


@router.api_route(PATH, methods=["POST", "PUT", "PATCH", "DELETE"])
def no_writes():
    return JSONResponse({"error": "read_only"}, status_code=405, headers={"Allow": "GET"})
