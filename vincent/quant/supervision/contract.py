"""Versioned, advisory-only contract between Vincent's server and the Rupaiyya Android application.

The app never talks to Supabase or holds Vincent/Rupaiyya credentials for this feed: Vincent's server builds the
payload from a supervision report (:func:`build_payload`) and serves it read-only (:mod:`.app_api`).

Contract ``vincent.rupaiyya.advisory/v1`` (additive changes only within v1; breaking changes bump the major):

    meta:      contract, generated_at_ms, as_of_ms, stale_after_ms, max_age_s, etag, snapshot_sha256,
               source_rows, boundary="advisory_only", capabilities (all false), verification summary
    portfolio: exposure figures (units, R at risk, concentration, slot use), blind/overdue counts
    signal_quality: verified trade statistics per segment (symbol / side / exit reason) with sample flags
    execution_quality: slippage, stop gaps, latency, fill rate, stored-result consistency, defect counts
    risk_warnings: each recommendation as {id, severity, category, title, explanation, evidence[], verified}
    strategy_audit: portfolio performance figures (expectancy, t-stat, PF, drawdown, Sharpe/Sortino, VaR/ES)

Every number is the verified figure's display string plus its ``agree`` flag; nothing is an instruction. The
payload contains no account identifiers and no order, sizing or parameter fields (enforced by
:func:`assert_advisory`). Lists are bounded so the response stays small on mobile.
"""
from __future__ import annotations

import hashlib
import hmac
import re
from typing import Any, Dict, List, Optional

from ..evaluation.protocol import canonical

CONTRACT = "vincent.rupaiyya.advisory/v1"
MAX_AGE_S = 300
STALE_AFTER_MS = 15 * 60 * 1000
MAX_ITEMS = 50
FORBIDDEN_KEYS = {"order", "orders", "quantity", "qty", "size", "leverage", "place_order", "execute", "set_params",
                  "new_params", "firebase_uid", "email", "token", "secret", "api_key"}


_PSEUDONYM = re.compile(r"/u_[0-9a-f]{16}")


def _clean(name: str) -> str:
    """Drop user pseudonyms from figure names: the app needs the signal, not whose position it was."""
    return _PSEUDONYM.sub("", name)


def _figs(figs: List[Dict[str, Any]], names: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    out = [{"name": _clean(f["name"]), "value": f["display"], "unit": f["unit"], "verified": bool(f["agree"]),
            "note": f.get("note") or None} for f in figs if names is None or f["name"] in names]
    return out[:MAX_ITEMS]


def build_payload(report: Dict[str, Any], generated_at_ms: int, max_age_s: int = MAX_AGE_S,
                  institutional: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    issues = report.get("issues", [])
    count = lambda code: sum(1 for i in issues if i["code"] == code)  # noqa: E731
    at = report["attribution"]
    seg = []
    for dim in ("symbol", "side", "close_reason"):
        for key, figs in sorted(at.get("groups", {}).get(dim, {}).items()):
            d = {f["name"].split(".", 1)[1]: f for f in figs}
            seg.append({"dimension": dim, "key": key, "trades": d["trades"]["display"],
                        "expectancy_r": d["expectancy_r"]["display"], "win_rate_pct": d["win_rate_pct"]["display"],
                        "profit_factor": d["profit_factor"]["display"],
                        "verified": all(f["agree"] for f in figs), "sample_ok": int(d["trades"]["value"] or 0) >= 30})
    warnings = [{"id": r["id"], "severity": r["severity"], "category": r["category"], "title": r["id"].replace("-", " ").title(),
                 "explanation": r["finding"], "what_to_review": r["suggested_review"],
                 "evidence": [{"name": _clean(e["name"]), "value": e["value"], "unit": e["unit"], "verified": e["agree"]} for e in r["evidence"]][:10],
                 "affected": len(r["refs"]), "verified": r["status"] == "verified"} for r in report["recommendations"]][:MAX_ITEMS]
    body = {
        "portfolio": {"figures": _figs(report["portfolio_risk"]["figures"]),
                      "blind_positions": len(report["portfolio_risk"]["blind"]),
                      "overdue_positions": len(report["portfolio_risk"]["overdue"])},
        "signal_quality": {"segments": seg[:MAX_ITEMS], "sample_ok": bool(at.get("sample_ok"))},
        "execution_quality": {"figures": _figs(report["execution_quality"]["figures"]),
                              "counts": report["execution_quality"]["counts"],
                              "defects": {"entry_beyond_stop": count("entry_beyond_stop"),
                                          "entry_beyond_tp1": count("entry_beyond_tp1"),
                                          "exit_label_sign_mismatch": count("exit_label_sign_mismatch"),
                                          "recorded_return_mismatch": count("recorded_return_mismatch")}},
        "risk_warnings": warnings,
        "strategy_audit": {"figures": _figs(at["figures"]), "excluded_trades": len(at.get("excluded", []))},
    }
    if institutional is not None:     # additive v1 section: output of supervision.institutional.check
        body["institutional_book"] = {"revision": institutional["revision"], "as_of_ms": institutional["as_of_ms"],
                                      "age_ms": institutional["age_ms"], "positions": institutional["positions"],
                                      "equity": institutional["equity"],
                                      "issues": [{"code": i["code"], "severity": i["severity"], "explanation": i["detail"]}
                                                 for i in institutional["issues"]][:MAX_ITEMS],
                                      "verified": all(f["agree"] for f in institutional["figures"])}
    meta = {"contract": CONTRACT, "generated_at_ms": generated_at_ms, "as_of_ms": report["snapshot"]["as_of_ms"],
            "stale_after_ms": report["snapshot"]["as_of_ms"] + STALE_AFTER_MS, "max_age_s": max_age_s,
            "snapshot_sha256": report["snapshot"]["sha256"], "source_rows": report["snapshot"]["counts"],
            "boundary": "advisory_only", "capabilities": report["capabilities"],
            "verification": {k: report["verification"][k] for k in ("figures", "agree", "defined")} |
                            {"disagree": len(report["verification"]["disagree"])}}
    meta["etag"] = hashlib.sha256(canonical(body).encode()).hexdigest()[:32]
    payload = {"meta": meta, **body}
    assert_advisory(payload)
    return payload


def assert_advisory(obj: Any, path: str = "") -> None:
    """Structural guarantee: no order/sizing/parameter/identity keys anywhere, all capabilities false."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k).lower() in FORBIDDEN_KEYS:
                raise ValueError(f"forbidden key {path}/{k}")
            assert_advisory(v, f"{path}/{k}")
        if path == "/meta" and (obj.get("boundary") != "advisory_only" or any(obj.get("capabilities", {}).values())):
            raise ValueError("payload is not advisory-only")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_advisory(v, f"{path}[{i}]")


def token_ok(presented: Optional[str], expected_sha256_hex: Optional[str]) -> bool:
    """Bearer check against a server-side SHA-256 of the token (the token itself is never stored)."""
    if not presented or not expected_sha256_hex or len(expected_sha256_hex) != 64:
        return False
    got = hashlib.sha256(presented.encode("utf-8")).hexdigest()
    return hmac.compare_digest(got, expected_sha256_hex.lower())


def respond(payload: Optional[Dict[str, Any]], now_ms: int, if_none_match: Optional[str] = None) -> Dict[str, Any]:
    """Status, headers and body for a GET (framework-independent so it can be tested and mounted anywhere)."""
    if payload is None:
        return {"status": 503, "headers": {"Cache-Control": "no-store"}, "body": {"error": "no_report_available"}}
    meta = payload["meta"]
    stale = now_ms > meta["stale_after_ms"]
    headers = {"ETag": f'"{meta["etag"]}"', "Cache-Control": f"private, max-age={0 if stale else meta['max_age_s']}",
               "X-Vincent-Contract": CONTRACT, "X-Vincent-Stale": "1" if stale else "0"}
    if if_none_match and if_none_match.strip('"') == meta["etag"] and not stale:
        return {"status": 304, "headers": headers, "body": None}
    return {"status": 200, "headers": headers, "body": dict(payload, meta=dict(meta, stale=stale))}
