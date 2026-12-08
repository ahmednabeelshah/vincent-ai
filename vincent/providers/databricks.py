"""Databricks credentials, HTTP 401/403 classification and an authorization circuit breaker.

Never returns, logs or formats a credential value. Callers get only fingerprints
(length, expected-prefix flag, 8 hex chars of SHA-256) for diagnostics.

Credential sources, in order:
  1. OAuth machine-to-machine (service principal): DATABRICKS_CLIENT_ID + DATABRICKS_CLIENT_SECRET.
     Tokens are minted at {host}/oidc/v1/token (scope all-apis), cached, refreshed before expiry
     and refreshed once after a 401/403 "expired/invalid token" answer.
  2. Personal access token: DATABRICKS_TOKEN (normalized: surrounding whitespace, quotes,
     embedded CR/LF and an accidental "Bearer " prefix are removed -- all common Vercel
     copy/paste mistakes that make every endpoint answer 403 "Invalid access token").
"""
from __future__ import annotations

import base64
import hashlib
import json
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

HOST_HELP = ("DATABRICKS_HOST must be the workspace URL, e.g. https://dbc-xxxx.cloud.databricks.com, "
             "https://adb-123.4.azuredatabricks.net or https://123.4.gcp.databricks.com")

_WORKSPACE_RX = re.compile(
    r"^(?:[a-z0-9-]+\.cloud\.databricks\.com|adb-\d+\.\d+\.azuredatabricks\.net|"
    r"\d+\.\d+\.gcp\.databricks\.com|[a-z0-9.-]+\.(?:cloud\.databricks\.com|azuredatabricks\.net|"
    r"gcp\.databricks\.com|databricks\.(?:us|mil|cn)|privatelink\.[a-z0-9.-]+))$")


# --------------------------------------------------------------------------- host
def host_problem(host: Optional[str]) -> Optional[str]:
    """Human-readable problem with DATABRICKS_HOST, or None. Never echoes query strings."""
    h = (host or "").strip().strip("'\"")
    if not h:
        return "DATABRICKS_HOST is not set. " + HOST_HELP
    if not re.match(r"^https?://", h, re.I):
        h = "https://" + h
    p = urllib.parse.urlsplit(h)
    name = (p.hostname or "").lower()
    if name.startswith("www."):
        name = name[4:]
    if name in ("databricks.com", "docs.databricks.com"):
        return "DATABRICKS_HOST points at the Databricks website, not a workspace. " + HOST_HELP
    if name.startswith("accounts.") and "databricks" in name:
        return ("DATABRICKS_HOST is the Databricks ACCOUNT console; model serving lives on a WORKSPACE host. "
                + HOST_HELP)
    if p.scheme.lower() != "https" and name not in ("127.0.0.1", "localhost"):
        return "DATABRICKS_HOST must use https://"
    if p.path.strip("/") or p.query or p.fragment:
        return ("DATABRICKS_HOST must be the bare workspace origin with no path, '?o=' query or fragment "
                "(remove anything after the host name). " + HOST_HELP)
    return None


def host_warning(host: Optional[str]) -> Optional[str]:
    """Non-fatal: host does not look like a known Databricks workspace pattern."""
    h = (host or "").strip().strip("'\"")
    name = (urllib.parse.urlsplit(h if "://" in h else "https://" + h).hostname or "").lower()
    if not name or name in ("127.0.0.1", "localhost") or _WORKSPACE_RX.match(name):
        return None
    return "DATABRICKS_HOST does not match a known Databricks workspace host pattern"


def base_url(host: str) -> str:
    h = host.strip().strip("'\"").rstrip("/")
    return h if re.match(r"^https?://", h, re.I) else "https://" + h


# --------------------------------------------------------------------------- tokens
def normalize_token(raw: Optional[str]) -> Tuple[str, List[str]]:
    """Return (clean_token, issue_codes). Issue codes are safe to show; the token is not."""
    issues: List[str] = []
    if raw is None:
        return "", ["missing"]
    t = raw
    if t != t.strip():
        issues.append("surrounding_whitespace")
        t = t.strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "'\"":
        issues.append("surrounding_quotes")
        t = t[1:-1].strip()
    if re.match(r"(?i)^bearer\s+", t):
        issues.append("bearer_prefix_included")
        t = re.sub(r"(?i)^bearer\s+", "", t)
    if re.search(r"\s", t):
        issues.append("embedded_whitespace")
        t = re.sub(r"\s+", "", t)
    if not t:
        issues.append("missing")
    elif not re.fullmatch(r"[A-Za-z0-9._~+/=-]+", t):
        issues.append("unexpected_characters")
    return t, issues


def fingerprint(token: str) -> Dict[str, Any]:
    return {"present": bool(token), "length": len(token),
            "pat_prefix": token.startswith("dapi"),
            "sha256_8": hashlib.sha256(token.encode()).hexdigest()[:8] if token else None}


def _jwt_exp(token: str) -> Optional[float]:
    parts = token.split(".")
    if len(parts) != 3:
        return None
    try:
        pad = parts[1] + "=" * (-len(parts[1]) % 4)
        exp = json.loads(base64.urlsafe_b64decode(pad)).get("exp")
        return float(exp) if exp is not None else None
    except Exception:
        return None


HttpFn = Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, bytes]]


def default_http(method: str, url: str, headers: Dict[str, str], body: Optional[bytes],
                 timeout: float) -> Tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read(1 << 20)
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.read(1 << 16)
        except Exception:
            return e.code, b""


class CredentialError(Exception):
    pass


class DatabricksCredentials:
    """Thread-safe token source. `token()` never logs; `source` is 'oauth_m2m', 'pat' or 'none'."""

    def __init__(self, env: Optional[Mapping[str, str]] = None, http: HttpFn = default_http,
                 clock: Callable[[], float] = time.time):
        import os
        self._env = env if env is not None else os.environ
        self._http, self._clock = http, clock
        self._lock = threading.Lock()
        self._cached: Optional[Tuple[str, float]] = None   # (token, expires_at)

    @property
    def source(self) -> str:
        if self._env.get("DATABRICKS_CLIENT_ID") and self._env.get("DATABRICKS_CLIENT_SECRET"):
            return "oauth_m2m"
        return "pat" if normalize_token(self._env.get("DATABRICKS_TOKEN"))[0] else "none"

    def configured(self) -> bool:
        return self.source != "none"

    def invalidate(self) -> None:
        with self._lock:
            self._cached = None

    def token(self, timeout: float = 10.0) -> str:
        src = self.source
        if src == "pat":
            return normalize_token(self._env.get("DATABRICKS_TOKEN"))[0]
        if src == "none":
            raise CredentialError("no Databricks credential configured")
        with self._lock:
            if self._cached and self._cached[1] - 60 > self._clock():
                return self._cached[0]
            self._cached = self._mint(timeout)
            return self._cached[0]

    def _mint(self, timeout: float) -> Tuple[str, float]:
        problem = host_problem(self._env.get("DATABRICKS_HOST"))
        if problem:
            raise CredentialError(problem)
        cid = self._env["DATABRICKS_CLIENT_ID"].strip()
        secret = normalize_token(self._env["DATABRICKS_CLIENT_SECRET"])[0]
        basic = base64.b64encode(f"{cid}:{secret}".encode()).decode()
        body = urllib.parse.urlencode({"grant_type": "client_credentials", "scope": "all-apis"}).encode()
        status, raw = self._http("POST", base_url(self._env["DATABRICKS_HOST"]) + "/oidc/v1/token",
                                 {"Authorization": "Basic " + basic,
                                  "Content-Type": "application/x-www-form-urlencoded"}, body, timeout)
        if status != 200:
            raise CredentialError(f"OAuth token request failed: HTTP {status} "
                                  f"({classify_auth_error(status, raw.decode('utf-8', 'replace')).reason})")
        try:
            data = json.loads(raw)
            tok = str(data["access_token"])
            ttl = float(data.get("expires_in", 3600))
        except Exception:
            raise CredentialError("OAuth token response malformed") from None
        exp = _jwt_exp(tok) or (self._clock() + ttl)
        return tok, min(exp, self._clock() + ttl)


# --------------------------------------------------------------------------- classification
@dataclass(frozen=True)
class AuthFailure:
    status: int
    scope: str        # 'provider' (every endpoint fails) or 'endpoint' (only this endpoint)
    reason: str       # stable code, safe to show
    hint: str


_RULES: List[Tuple[str, str, str, str]] = [
    # (regex on body, scope, reason, hint)
    (r"ip access list|source ip|ip address .* (?:is )?(?:not allowed|blocked)|ip_access",
     "provider", "ip_blocked",
     "The workspace IP access list rejects the caller. Vercel egress IPs are dynamic: allow them "
     "(Vercel Secure Compute / static egress) or remove the IP restriction for this token."),
    (r"expired", "provider", "token_expired",
     "Token expired. Create a new PAT, or switch to OAuth M2M (DATABRICKS_CLIENT_ID/SECRET) which refreshes."),
    (r"invalid access token|invalid token|credential was not sent|invalid_client|unauthenticated|"
     r"could not authenticate|token is invalid|malformed",
     "provider", "invalid_token",
     "Token rejected by this workspace: wrong/revoked token, token from a different workspace than "
     "DATABRICKS_HOST, or a copy/paste error in the Vercel variable."),
    (r"token usage|not authorized to use tokens|personal access tokens? (?:are|is) (?:disabled|not enabled)",
     "provider", "tokens_disabled",
     "Workspace admin has disabled or restricted personal access tokens for this identity."),
    (r"foundation model|pay[- ]per[- ]token|not enabled for (?:this|your) workspace|feature .* not enabled|"
     r"region",
     "provider", "workspace_feature_unavailable",
     "Foundation Model APIs are not enabled/available for this workspace or region."),
    (r"permission_denied|does not have|can_query|not authorized to (?:access|query)|insufficient permissions|"
     r"forbidden",
     "endpoint", "endpoint_permission_denied",
     "This identity lacks CAN QUERY on the serving endpoint (Serving > endpoint > Permissions)."),
]


def classify_auth_error(status: int, body: str) -> AuthFailure:
    text = " ".join((body or "").split()).lower()
    for rx, scope, reason, hint in _RULES:
        if re.search(rx, text):
            return AuthFailure(status, scope, reason, hint)
    if status == 401:
        return AuthFailure(status, "provider", "unauthenticated", "Credential missing or rejected (401).")
    return AuthFailure(status, "endpoint", "forbidden_unclassified",
                       "HTTP 403 without a recognised reason; run the provider diagnostics.")


# --------------------------------------------------------------------------- breaker
class AuthBreaker:
    """Remembers authorization failures so routing skips dead providers/endpoints instantly.

    Endpoint-scope failures on >= `escalate_after` distinct endpoints of one provider within the
    window escalate to provider scope (an unclassified 403 everywhere is a credential problem).
    """

    def __init__(self, provider_s: float = 600.0, endpoint_s: float = 1800.0, escalate_after: int = 2,
                 clock: Callable[[], float] = time.monotonic):
        self.provider_s, self.endpoint_s, self.escalate_after = provider_s, endpoint_s, escalate_after
        self._clock = clock
        self._lock = threading.Lock()
        self._provider: Dict[str, Tuple[float, AuthFailure]] = {}
        self._endpoint: Dict[Tuple[str, str], Tuple[float, AuthFailure]] = {}

    def record(self, provider: str, endpoint: str, f: AuthFailure) -> str:
        now = self._clock()
        with self._lock:
            if f.scope == "provider":
                self._provider[provider] = (now + self.provider_s, f)
                return "provider"
            self._endpoint[(provider, endpoint)] = (now + self.endpoint_s, f)
            live = [k for k, (until, _) in self._endpoint.items() if k[0] == provider and until > now]
            if len(live) >= self.escalate_after and all(
                    self._endpoint[k][1].reason == "forbidden_unclassified" for k in live):
                self._provider[provider] = (now + self.provider_s, f)
                return "provider"
            return "endpoint"

    def blocked(self, provider: str, endpoint: Optional[str] = None) -> Optional[AuthFailure]:
        now = self._clock()
        with self._lock:
            p = self._provider.get(provider)
            if p and p[0] > now:
                return p[1]
            if endpoint is not None:
                e = self._endpoint.get((provider, endpoint))
                if e and e[0] > now:
                    return e[1]
        return None

    def success(self, provider: str, endpoint: str) -> None:
        with self._lock:
            self._provider.pop(provider, None)
            self._endpoint.pop((provider, endpoint), None)

    def reset(self) -> None:
        with self._lock:
            self._provider.clear()
            self._endpoint.clear()

    def snapshot(self) -> Dict[str, Any]:
        now = self._clock()
        with self._lock:
            return {
                "providers": {p: {"reason": f.reason, "status": f.status, "retry_in_s": round(u - now)}
                              for p, (u, f) in self._provider.items() if u > now},
                "endpoints": {f"{p}:{e}": {"reason": f.reason, "status": f.status, "retry_in_s": round(u - now)}
                              for (p, e), (u, f) in self._endpoint.items() if u > now},
            }


BREAKER = AuthBreaker()
