"""Fail-closed bearer/X-Vincent-Key authentication with constant-time compare and per-client failure throttling."""
from __future__ import annotations

import hmac
import os
import time
from collections import OrderedDict
from threading import Lock
from typing import Dict, Optional, Tuple

from fastapi import Header, HTTPException, Request

FAIL_LIMIT, FAIL_WINDOW, MAX_CLIENTS = 10, 60.0, 4096
_fail_lock = Lock()
_fails: Dict[str, Tuple[int, float]] = OrderedDict()


def require_key(request: Request = None, x_vincent_key: Optional[str] = Header(default=None),
                authorization: Optional[str] = Header(default=None)) -> None:
    expected = os.environ.get("VINCENT_API_KEY")
    if not expected:
        if os.environ.get("VINCENT_ALLOW_ANONYMOUS", "").strip().lower() in ("1", "true", "yes"):
            return
        raise HTTPException(503, "Server auth not configured: set VINCENT_API_KEY (or VINCENT_ALLOW_ANONYMOUS=1 for local dev)")
    client = request.client.host if request is not None and request.client else "unknown"
    supplied = x_vincent_key or ""
    if not supplied and authorization and authorization.lower().startswith("bearer "):
        supplied = authorization[7:].strip()
    valid = hmac.compare_digest(supplied.encode(), expected.encode())
    with _fail_lock:
        now = time.monotonic()
        # Windows enter in chronological order. Updating an active count preserves its position.
        while _fails:
            oldest = next(iter(_fails))
            if now - _fails[oldest][1] < FAIL_WINDOW:
                break
            del _fails[oldest]
        n, start = _fails.get(client, (0, now))
        if n >= FAIL_LIMIT:
            raise HTTPException(429, "Too many failed authentication attempts")
        if valid:
            _fails.pop(client, None)
            return
        if client not in _fails and len(_fails) >= MAX_CLIENTS:
            raise HTTPException(429, "Too many failed authentication attempts")
        _fails[client] = (n + 1, start)
    raise HTTPException(401, "Invalid or missing API key")
