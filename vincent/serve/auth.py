"""Fail-closed bearer/X-Vincent-Key authentication with constant-time compare and per-client failure throttling."""
from __future__ import annotations

import hmac
import os
import time
from typing import Dict, Optional, Tuple

from fastapi import Header, HTTPException, Request

FAIL_LIMIT, FAIL_WINDOW = 10, 60.0
_fails: Dict[str, Tuple[int, float]] = {}


def require_key(request: Request, x_vincent_key: Optional[str] = Header(default=None),
                authorization: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("VINCENT_API_KEY")
    if not expected:
        if os.environ.get("VINCENT_ALLOW_ANONYMOUS", "").lower() in ("1", "true", "yes"):
            return
        raise HTTPException(503, "Server auth not configured: set VINCENT_API_KEY (or VINCENT_ALLOW_ANONYMOUS=1 for local dev)")
    client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    n, start = _fails.get(client, (0, now))
    if now - start > FAIL_WINDOW:
        n, start = 0, now
    if n >= FAIL_LIMIT:
        raise HTTPException(429, "Too many failed authentication attempts")
    supplied = x_vincent_key or ""
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    if not hmac.compare_digest(supplied.encode(), expected.encode()):
        _fails[client] = (n + 1, start)
        raise HTTPException(401, "Invalid or missing API key")
    _fails.pop(client, None)
