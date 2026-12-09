"""Read-only HTTP endpoint serving the advisory contract to the Rupaiyya app (FastAPI router + boundary middleware).

Mounted on Vincent's API by :func:`mount` (``api/index.py`` calls it after its CORS middleware is installed):

    from vincent.quant.supervision.app_api import mount
    mount(app)

Server-side configuration (never in the app, the repo, logs or URLs):

* ``VINCENT_APP_TOKEN_SHA256`` — hex SHA-256 of the caller's bearer token (base64url, >= 256 bits). Only the hash
  lives on the server; comparison is constant-time. Independent of ``VINCENT_API_KEY`` /
  ``VINCENT_ALLOW_ANONYMOUS``: neither the chat API key nor anonymous mode opens this endpoint.
* ``VINCENT_ADVISORY_REPORT`` — path of the latest supervision report JSON (``scripts/supervise_rupaiyya.py``
  output), opened read-only. Only the server operator controls it; no request input reaches the path.
* ``VINCENT_ADVISORY_EXPIRE_S`` — optional hard expiry for a report's snapshot age (default 72 h, clamped to
  [15 min, 30 days]).

Freshness policy (documented in ``docs/ANDROID_VINCENT_INTEGRATION.md``): age = server now − snapshot ``as_of``.
* age <= 15 min: fresh — 200, ``meta.stale=false``, ``Cache-Control: private, max-age=300``, 304 on a matching
  ``If-None-Match``.
* 15 min < age <= expiry: stale — still 200 (a supervision audit of the last snapshot stays meaningful for
  hours, and hiding it would hide the risk warnings too) but ``meta.stale=true``, ``X-Vincent-Stale: 1``,
  ``max-age=0`` and never 304, so the app must show a stale banner with the as-of time.
* age > expiry: 503 ``report_expired`` — an outdated risk posture is not presented as current.
* as_of more than 5 min in the future: 503 ``report_invalid`` (clock or export error).

Request handling order: boundary middleware (browser ``Origin`` → 403; strips any CORS header) → method (writes →
405) → query string (→ 400; credentials never travel in URLs) → configuration (→ 503) → per-client failure
lockout (→ 429) → token (→ 401) → per-client rate limit (→ 429) → contract negotiation (→ 400/406) → report load,
schema validation, freshness, payload schema/boundary/size checks (→ 503) → 200/304. Every error is
``{"error": {"code", "message"}}`` with ``Cache-Control: no-store``; no stack trace is ever returned.
Throttle state is per process (per serverless instance); the 256-bit token is the actual protection.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

from fastapi import APIRouter, Request
from fastapi.responses import Response

from .contract import CONTRACT, assert_advisory, build_payload, error_body, respond, token_ok
from .contract_schema import REPORT_SCHEMA, response_schema, validate

router = APIRouter()
PATH = "/v1/rupaiyya/advisory"
PATH_PREFIX = "/v1/rupaiyya"
ALLOW = "GET, HEAD, OPTIONS"
VARY = "Authorization, Accept, X-Vincent-Contract"
JSON_TYPE = "application/json; charset=utf-8"
VND_TYPE = "application/vnd.vincent.rupaiyya.advisory.v1+json; charset=utf-8"

MAX_REPORT_BYTES = 16 * 1024 * 1024     # a real report is ~0.6 MB
MAX_PAYLOAD_BYTES = 256 * 1024          # a real payload is ~21 kB; refuse rather than ship megabytes to a phone
DEFAULT_EXPIRE_S, MIN_EXPIRE_S, MAX_EXPIRE_S = 72 * 3600, 15 * 60, 30 * 24 * 3600
FUTURE_SKEW_MS = 5 * 60 * 1000
FAIL_LIMIT, FAIL_WINDOW_S = 10, 60.0    # bad tokens per client per window before lockout (as vincent.http_auth)
RATE_LIMIT, RATE_WINDOW_S = 120, 60.0   # authenticated requests per client per window
MAX_CLIENTS = 4096
TOKEN_FORMAT = re.compile(r"^[A-Za-z0-9_-]{43,128}$")   # base64url, >= 256 bits (same rule as Rupaiyya's edge fn)
_HASH_FORMAT = re.compile(r"^[0-9a-fA-F]{64}$")
_CONTRACT_HEADER = re.compile(r"^(?:vincent\.rupaiyya\.advisory/)?v?([0-9]{1,3})(?:\.[0-9]{1,3})?$")
_VND = re.compile(r"^application/vnd\.vincent\.rupaiyya\.advisory(?:\.v([0-9]{1,3}))?\+json$")
_IDENTIFIERS = re.compile(r"u_[0-9a-f]{16}|anon-[0-9a-f]{12}")   # snapshot / ingest user pseudonym formats
_SCHEMA = response_schema()


def _now_ms() -> int:                    # patched in tests
    return int(time.time() * 1000)


class _Window:
    """Fixed-window counter per client with bounded memory (pattern of ``vincent.http_auth``)."""

    def __init__(self, limit: int, window_s: float):
        self.limit, self.window_s = limit, window_s
        self._lock = threading.Lock()
        self._hits: "OrderedDict[str, Tuple[int, float]]" = OrderedDict()
        self.clock = time.monotonic       # instance attribute so tests can move time without patching the loop

    def _expire(self, now: float) -> None:
        while self._hits:
            oldest = next(iter(self._hits))
            if now - self._hits[oldest][1] < self.window_s:
                break
            del self._hits[oldest]

    def blocked(self, client: str) -> Optional[int]:
        """Seconds until the client may retry, or None when it is under the limit."""
        with self._lock:
            now = self.clock()
            self._expire(now)
            n, start = self._hits.get(client, (0, now))
            return max(1, int(self.window_s - (now - start)) + 1) if n >= self.limit else None

    def hit(self, client: str) -> Optional[int]:
        """Count one event; return retry seconds when this pushes the client over the limit (or memory is full)."""
        with self._lock:
            now = self.clock()
            self._expire(now)
            if client not in self._hits and len(self._hits) >= MAX_CLIENTS:
                return int(self.window_s)
            n, start = self._hits.get(client, (0, now))
            self._hits[client] = (n + 1, start)
            return max(1, int(self.window_s - (now - start)) + 1) if n + 1 > self.limit else None

    def clear(self, client: Optional[str] = None) -> None:
        with self._lock:
            if client is None:
                self._hits.clear()
            else:
                self._hits.pop(client, None)


FAILURES = _Window(FAIL_LIMIT, FAIL_WINDOW_S)
REQUESTS = _Window(RATE_LIMIT, RATE_WINDOW_S)


class AdvisoryError(Exception):
    def __init__(self, status: int, code: str, message: str, headers: Optional[Dict[str, str]] = None):
        super().__init__(code)
        self.status, self.code, self.message, self.headers = status, code, message, headers or {}


def _json(body: Any, status: int, headers: Dict[str, str], media_type: str = JSON_TYPE) -> Response:
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return Response(data, status_code=status, media_type=media_type,
                    headers={"X-Content-Type-Options": "nosniff", **headers})


def _error(status: int, code: str, message: str, headers: Optional[Dict[str, str]] = None) -> Response:
    return _json(error_body(code, message), status,
                 {"Cache-Control": "no-store", "Vary": VARY, "X-Vincent-Contract": CONTRACT, **(headers or {})})


def _negotiate(accept: Optional[str], contract: Optional[str]) -> str:
    """Return the response media type, or raise 400/406. Only major version 1 exists."""
    if contract is not None:
        m = _CONTRACT_HEADER.fullmatch(contract.strip())
        if not m:
            raise AdvisoryError(400, "invalid_contract_header",
                                "X-Vincent-Contract must look like 'vincent.rupaiyya.advisory/v1' or 'v1'.")
        if int(m.group(1)) != 1:
            raise AdvisoryError(406, "unsupported_contract", f"Only {CONTRACT} is served.")
    if not accept or not accept.strip():
        return JSON_TYPE
    json_ok = vnd_ok = other_major = False
    for part in accept[:1024].split(",")[:32]:
        fields = [f.strip() for f in part.split(";")]
        mtype = fields[0].lower()
        params = dict((p.split("=", 1)[0].strip().lower(), p.split("=", 1)[1].strip().strip('"'))
                      for p in fields[1:] if "=" in p)
        try:
            if float(params.get("q", "1")) <= 0:
                continue
        except ValueError:
            continue
        if mtype in ("*/*", "application/*", "application/json"):
            json_ok = True
        m = _VND.fullmatch(mtype)
        if m:
            major = m.group(1) or params.get("v") or params.get("version") or "1"
            if major.lstrip("v") == "1":
                vnd_ok = True
            else:
                other_major = True
    if json_ok:
        return JSON_TYPE
    if vnd_ok:
        return VND_TYPE
    if other_major:
        raise AdvisoryError(406, "unsupported_contract", f"Only {CONTRACT} is served.")
    raise AdvisoryError(406, "not_acceptable", "Accept must allow application/json.")


def _expire_s() -> int:
    try:
        return min(MAX_EXPIRE_S, max(MIN_EXPIRE_S, int(os.environ.get("VINCENT_ADVISORY_EXPIRE_S", DEFAULT_EXPIRE_S))))
    except ValueError:
        return DEFAULT_EXPIRE_S


_cache_lock = threading.Lock()
_cache: Dict[str, Any] = {}


def _load_payload() -> Dict[str, Any]:
    """Read, validate and convert the configured report; cached per (path, inode, size, mtime)."""
    path = os.environ.get("VINCENT_ADVISORY_REPORT", "")
    try:
        st = os.stat(path) if path else None
    except (OSError, ValueError):
        st = None
    if st is None or not os.path.isfile(path):
        raise AdvisoryError(503, "no_report_available", "No advisory report is available yet.")
    if st.st_size > MAX_REPORT_BYTES:
        raise AdvisoryError(503, "report_too_large", "The advisory report exceeds the server's size limit.")
    key = (path, st.st_ino, st.st_size, st.st_mtime_ns)
    with _cache_lock:
        if _cache.get("key") == key:
            return _cache["payload"]
    try:
        with open(path, "rb") as fh:
            raw = fh.read(MAX_REPORT_BYTES + 1)
        if len(raw) > MAX_REPORT_BYTES:
            raise AdvisoryError(503, "report_too_large", "The advisory report exceeds the server's size limit.")
        report = json.loads(raw.decode("utf-8"))
    except AdvisoryError:
        raise
    except (OSError, UnicodeDecodeError, ValueError, RecursionError):
        raise AdvisoryError(503, "report_corrupt", "The advisory report could not be read.") from None
    if validate(report, REPORT_SCHEMA, limit=1):
        raise AdvisoryError(503, "report_invalid", "The advisory report failed schema validation.")
    try:
        payload = build_payload(report, generated_at_ms=st.st_mtime_ns // 1_000_000)
    except (KeyError, TypeError, ValueError, AttributeError, IndexError):
        raise AdvisoryError(503, "report_invalid", "The advisory report could not be converted.") from None
    with _cache_lock:
        _cache.update(key=key, payload=payload)
    return payload


def _check_body(body: Dict[str, Any], media_type: str) -> bytes:
    if validate(body, _SCHEMA, limit=1):
        raise AdvisoryError(503, "payload_invalid", "The advisory payload failed contract validation.")
    try:
        assert_advisory(body)
    except ValueError:
        raise AdvisoryError(503, "payload_invalid", "The advisory payload failed the advisory-only check.") from None
    data = json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    if _IDENTIFIERS.search(data.decode("utf-8")):
        raise AdvisoryError(503, "payload_invalid", "The advisory payload contained an identifier.")
    if len(data) > MAX_PAYLOAD_BYTES:
        raise AdvisoryError(503, "payload_too_large", "The advisory payload exceeds the size limit.")
    return data


def _serve(request: Request) -> Response:
    h = request.headers
    if request.url.query:
        raise AdvisoryError(400, "query_not_supported", "This endpoint takes no query parameters.")
    expected = os.environ.get("VINCENT_APP_TOKEN_SHA256", "").strip()
    if not _HASH_FORMAT.fullmatch(expected):
        raise AdvisoryError(503, "not_configured", "The advisory endpoint is not configured on this server.")
    client = request.client.host if request.client else "unknown"
    retry = FAILURES.blocked(client)
    if retry is not None:
        raise AdvisoryError(429, "too_many_failed_attempts", "Too many failed authentication attempts.",
                            {"Retry-After": str(retry)})
    auth = h.get("authorization", "")
    token = auth[7:] if auth[:7].lower() == "bearer " else ""
    if not (TOKEN_FORMAT.fullmatch(token) and token_ok(token, expected)):
        FAILURES.hit(client)
        raise AdvisoryError(401, "unauthorized", "A valid bearer token is required.",
                            {"WWW-Authenticate": 'Bearer realm="vincent-advisory"'})
    FAILURES.clear(client)
    retry = REQUESTS.hit(client)
    if retry is not None:
        raise AdvisoryError(429, "rate_limited", "Too many requests.", {"Retry-After": str(retry)})
    media_type = _negotiate(h.get("accept"), h.get("x-vincent-contract"))
    now = _now_ms()
    payload = _load_payload()
    as_of = payload["meta"]["as_of_ms"]
    if as_of > now + FUTURE_SKEW_MS:
        raise AdvisoryError(503, "report_invalid", "The advisory report is dated in the future.")
    if now - as_of > _expire_s() * 1000:
        raise AdvisoryError(503, "report_expired", "The latest advisory report is too old to serve.")
    r = respond(payload, now, h.get("if-none-match"))
    headers = {**r["headers"], "Vary": VARY}
    if r["status"] == 304:
        return Response(status_code=304, headers=headers)
    data = _check_body(r["body"], media_type)
    if request.method == "HEAD":
        return Response(status_code=200, media_type=media_type,
                        headers={"X-Content-Type-Options": "nosniff", **headers, "Content-Length": str(len(data))})
    return Response(data, status_code=200, media_type=media_type, headers={"X-Content-Type-Options": "nosniff", **headers})


@router.api_route(PATH, methods=["GET", "HEAD"], include_in_schema=False)
def advisory(request: Request) -> Response:
    try:
        return _serve(request)
    except AdvisoryError as e:
        return _error(e.status, e.code, e.message, e.headers)
    except Exception:  # noqa: BLE001 — never leak a stack trace to the app
        return _error(500, "internal_error", "Internal error.")


@router.options(PATH, include_in_schema=False)
def advisory_options() -> Response:
    return Response(status_code=204, headers={"Allow": ALLOW, "Cache-Control": "no-store"})


@router.api_route(PATH, methods=["POST", "PUT", "PATCH", "DELETE", "TRACE"], include_in_schema=False)
def no_writes() -> Response:
    return _error(405, "method_not_allowed", "This endpoint is read-only.", {"Allow": ALLOW})


def _is_advisory_path(path: str) -> bool:
    return path == PATH_PREFIX or path.startswith(PATH_PREFIX + "/")


class AdvisoryBoundaryMiddleware:
    """Keeps the machine-only endpoint out of browsers, whatever the app-wide CORS policy is.

    Any request under ``/v1/rupaiyya`` carrying an ``Origin`` header (every cross-origin browser fetch and every
    CORS preflight) is refused with 403 before the CORS middleware can answer it, and ``Access-Control-*``
    response headers are stripped as defence in depth. Must be the outermost middleware (``mount`` adds it last)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not _is_advisory_path(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        if any(k.lower() == b"origin" for k, _ in scope.get("headers", [])):
            resp = _error(403, "browser_origin_not_allowed", "This endpoint is not available to browsers.")
            await resp(scope, receive, send)
            return

        async def send_stripped(message):
            if message.get("type") == "http.response.start":
                message = dict(message, headers=[(k, v) for k, v in message.get("headers", [])
                                                 if not k.lower().startswith(b"access-control-")])
            await send(message)

        await self.app(scope, receive, send_stripped)


def mount(app) -> None:
    """Include the router and install the boundary middleware as the outermost layer (call after CORS)."""
    app.include_router(router)
    app.add_middleware(AdvisoryBoundaryMiddleware)
