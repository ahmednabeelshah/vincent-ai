"""Secure provider diagnostics for Databricks model serving (and configured fallbacks).

Levels:
  static  -- no network: variable presence, host shape, token copy/paste defects, fingerprints.
  probe   -- free management GETs only: token identity (SCIM Me), serving-endpoint list, per-endpoint
             state and (where permitted) permissions. No model invocation.
  invoke  -- one 1-token chat request per endpoint. Pay-per-token endpoints are BILLED, so this needs
             allow_paid=True explicitly.

Output never contains credential values, user names/emails (hashed) or raw response bodies beyond a
short, redacted excerpt.
"""
from __future__ import annotations

import hashlib
import json
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional

from vincent.providers.databricks import (DatabricksCredentials, HttpFn, base_url, classify_auth_error,
                                          default_http, fingerprint, host_problem, host_warning,
                                          normalize_token)

_SECRETISH = re.compile(r"(dapi[0-9a-f]{20,}|dose[0-9a-f]{20,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]*|"
                        r"AIza[0-9A-Za-z_-]{20,}|sk-[A-Za-z0-9_-]{16,}|[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})")


def redact(text: str, secrets: Iterable[str] = ()) -> str:
    out = text or ""
    for s in secrets:
        if s and len(s) >= 6:
            out = out.replace(s, "[REDACTED]")
    return _SECRETISH.sub("[REDACTED]", out)


def _excerpt(raw: bytes, secrets: Iterable[str]) -> str:
    return redact(" ".join(raw.decode("utf-8", "replace").split())[:240], secrets)


def static_report(env: Mapping[str, str], endpoints: List[str]) -> Dict[str, Any]:
    host = env.get("DATABRICKS_HOST")
    tok, issues = normalize_token(env.get("DATABRICKS_TOKEN"))
    creds = DatabricksCredentials(env)
    findings: List[Dict[str, str]] = []
    hp = host_problem(host)
    if hp:
        findings.append({"severity": "error", "code": "host_invalid", "detail": hp})
    hw = None if hp else host_warning(host)
    if hw:
        findings.append({"severity": "warning", "code": "host_unrecognised", "detail": hw})
    if creds.source == "none":
        findings.append({"severity": "error", "code": "no_credential",
                         "detail": "Set DATABRICKS_TOKEN or DATABRICKS_CLIENT_ID + DATABRICKS_CLIENT_SECRET."})
    for code in issues:
        if code != "missing":
            fatal = code == "unexpected_characters"
            findings.append({"severity": "error" if fatal else "warning", "code": "token_" + code,
                             "detail": "DATABRICKS_TOKEN value has a copy/paste defect (" + code + "); " + (
                                 "the token contains characters no Databricks token has: re-copy it."
                                 if fatal else "Vincent repairs this at request time, but fix the Vercel variable.")})
    if tok and not tok.startswith("dapi") and creds.source == "pat":
        findings.append({"severity": "warning", "code": "token_not_pat_shaped",
                         "detail": "Token does not start with 'dapi' (PAT). OAuth access tokens expire in ~1h: "
                                   "use DATABRICKS_CLIENT_ID/SECRET for automatic refresh."})
    if env.get("DATABRICKS_CLIENT_ID") and not env.get("DATABRICKS_CLIENT_SECRET"):
        findings.append({"severity": "error", "code": "oauth_incomplete",
                         "detail": "DATABRICKS_CLIENT_ID set without DATABRICKS_CLIENT_SECRET."})
    fallbacks = {k: bool(env.get(k)) for k in ("GEMINI_API_KEY", "OPENROUTER_API_KEY")}
    if not any(fallbacks.values()):
        findings.append({"severity": "warning", "code": "no_fallback_provider",
                         "detail": "No non-Databricks provider is configured, so a Databricks 403 leaves "
                                   "Vincent with no model."})
    return {"credential_source": creds.source, "token": fingerprint(tok), "host_ok": hp is None,
            "fallback_keys_present": fallbacks, "endpoints": endpoints, "findings": findings}


def _get(http: HttpFn, url: str, token: str, timeout: float):
    return http("GET", url, {"Authorization": f"Bearer {token}", "Accept": "application/json",
                             "User-Agent": "vincent-diagnostics/1.0"}, None, timeout)


def diagnose(env: Mapping[str, str], endpoints: List[str], probe: bool = False, invoke: bool = False,
             allow_paid: bool = False, http: HttpFn = default_http, timeout: float = 10.0) -> Dict[str, Any]:
    report = static_report(env, endpoints)
    report["level"] = "invoke" if invoke else "probe" if probe else "static"
    if invoke and not allow_paid:
        report["findings"].append({"severity": "error", "code": "invoke_refused",
                                   "detail": "Invocation can incur pay-per-token charges; pass allow_paid=True "
                                             "only with the owner's authorization."})
        invoke = False
    if not (probe or invoke) or not report["host_ok"] or report["credential_source"] == "none":
        report["verdict"] = _verdict(report)
        return report
    creds = DatabricksCredentials(env, http=http)
    secrets = [v for k, v in env.items() if v and re.search(r"TOKEN|SECRET|KEY|PASSWORD", k)]
    base = base_url(env["DATABRICKS_HOST"])
    try:
        tok = creds.token(timeout)
    except Exception as e:  # noqa: BLE001 -- message is ours, already credential-free
        report["identity"] = {"ok": False, "error": redact(str(e), secrets)}
        report["verdict"] = _verdict(report)
        return report
    secrets.append(tok)

    st, raw = _get(http, base + "/api/2.0/preview/scim/v2/Me", tok, timeout)
    ident: Dict[str, Any] = {"ok": st == 200, "status": st}
    if st == 200:
        try:
            me = json.loads(raw)
            name = str(me.get("userName") or me.get("displayName") or "")
            ident["principal_sha256_8"] = hashlib.sha256(name.encode()).hexdigest()[:8] if name else None
            ident["service_principal"] = "ServicePrincipal" in json.dumps(me.get("schemas", []))
        except ValueError:
            pass
    elif st in (401, 403):
        f = classify_auth_error(st, raw.decode("utf-8", "replace"))
        ident.update(reason=f.reason, hint=f.hint, body=_excerpt(raw, secrets))
    else:
        ident["body"] = _excerpt(raw, secrets)
    report["identity"] = ident

    st, raw = _get(http, base + "/api/2.0/serving-endpoints", tok, timeout)
    listed: Dict[str, Dict[str, Any]] = {}
    report["list_endpoints"] = {"status": st}
    if st == 200:
        try:
            for e in json.loads(raw).get("endpoints", []):
                listed[e.get("name")] = e
        except ValueError:
            pass
        report["list_endpoints"]["count"] = len(listed)
    elif st in (401, 403):
        f = classify_auth_error(st, raw.decode("utf-8", "replace"))
        report["list_endpoints"].update(reason=f.reason, hint=f.hint)

    rows = []
    for name in endpoints:
        row: Dict[str, Any] = {"endpoint": name, "listed": name in listed}
        st, raw = _get(http, f"{base}/api/2.0/serving-endpoints/{name}", tok, timeout)
        row["get_status"] = st
        if st == 200:
            try:
                e = json.loads(raw)
                state = e.get("state") or {}
                row["ready"] = state.get("ready")
                row["config_update"] = state.get("config_update")
                eid = e.get("id")
            except ValueError:
                eid = None
            if eid:
                pst, praw = _get(http, f"{base}/api/2.0/permissions/serving-endpoints/{eid}", tok, timeout)
                row["permissions_status"] = pst
                if pst == 200:
                    try:
                        levels = {p.get("permission_level") for acl in json.loads(praw).get("access_control_list", [])
                                  for p in acl.get("all_permissions", [])}
                        row["permission_levels_seen"] = sorted(x for x in levels if x)
                    except ValueError:
                        pass
        elif st in (401, 403):
            f = classify_auth_error(st, raw.decode("utf-8", "replace"))
            row.update(reason=f.reason, scope=f.scope, hint=f.hint)
        elif st == 404:
            row["reason"] = "endpoint_not_found"
            row["hint"] = "Endpoint name not present in this workspace (retired model or wrong workspace)."
        if invoke:
            body = json.dumps({"messages": [{"role": "user", "content": "ping"}], "max_tokens": 1}).encode()
            ist, iraw = http("POST", f"{base}/serving-endpoints/{name}/invocations",
                             {"Authorization": f"Bearer {tok}", "Content-Type": "application/json"}, body, timeout)
            row["invoke_status"] = ist
            if ist in (401, 403):
                f = classify_auth_error(ist, iraw.decode("utf-8", "replace"))
                row.update(invoke_reason=f.reason, invoke_hint=f.hint, invoke_body=_excerpt(iraw, secrets))
        rows.append(row)
    report["endpoint_checks"] = rows
    report["verdict"] = _verdict(report)
    return report


def _verdict(r: Dict[str, Any]) -> Dict[str, Any]:
    errors = [f["code"] for f in r["findings"] if f["severity"] == "error"]
    ident = r.get("identity")
    if ident and not ident.get("ok"):
        return {"status": "credential_rejected", "reason": ident.get("reason", "identity_check_failed"),
                "hint": ident.get("hint", ""), "config_errors": errors}
    rows = r.get("endpoint_checks") or []
    denied = [x["endpoint"] for x in rows if x.get("get_status") in (401, 403) or x.get("invoke_status") in (401, 403)]
    missing = [x["endpoint"] for x in rows if x.get("get_status") == 404]
    if errors:
        return {"status": "misconfigured", "config_errors": errors}
    if denied and len(denied) == len(rows):
        return {"status": "all_endpoints_denied", "endpoints": denied,
                "hint": "Credential is valid but lacks access to every endpoint: grant CAN QUERY, check "
                        "workspace Foundation Model API availability, or IP access lists."}
    if denied or missing:
        return {"status": "partial", "denied": denied, "missing": missing}
    return {"status": "ok" if rows else "static_only", "config_errors": errors}
