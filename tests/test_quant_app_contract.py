"""Advisory contract + read-only endpoint for the Rupaiyya Android app (real anonymised export as input)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from vincent.quant.supervision import supervise
from vincent.quant.supervision.app_api import PATH, router
from vincent.quant.supervision.contract import CONTRACT, assert_advisory, build_payload, respond, token_ok
from vincent.quant.supervision.ingest import load_export_file

ROOT = Path(__file__).resolve().parents[1] / "data" / "rupaiyya_real"


@pytest.fixture(scope="module")
def report():
    return supervise(load_export_file(str(ROOT / "paper_export_20261209.txt"), str(ROOT / "paper_export_20261209.manifest.json")),
                     check_pins=False)


@pytest.fixture(scope="module")
def payload(report):
    return build_payload(report, generated_at_ms=report["snapshot"]["as_of_ms"])


def test_payload_contract(payload):
    m = payload["meta"]
    assert m["contract"] == CONTRACT and m["boundary"] == "advisory_only" and not any(m["capabilities"].values())
    assert set(payload) == {"meta", "portfolio", "signal_quality", "execution_quality", "risk_warnings", "strategy_audit"}
    assert payload["execution_quality"]["defects"]["entry_beyond_stop"] == 64
    assert any(w["id"] == "EXECUTION-FILL-OUTSIDE-PLAN" and w["verified"] for w in payload["risk_warnings"])
    assert len(json.dumps(payload)) < 200_000
    assert "anon-" not in json.dumps(payload) and "u_" not in json.dumps(payload["risk_warnings"])


def test_etag_deterministic_and_forbidden_keys(report, payload):
    assert build_payload(report, 1)["meta"]["etag"] == payload["meta"]["etag"]
    with pytest.raises(ValueError):
        assert_advisory({"risk_warnings": [{"order": {"side": "BUY"}}]})
    with pytest.raises(ValueError):
        assert_advisory({"meta": {"boundary": "advisory_only", "capabilities": {"place_orders": True}}})


def test_respond_caching_and_staleness(payload):
    m = payload["meta"]
    r = respond(payload, m["as_of_ms"] + 1000)
    assert r["status"] == 200 and r["headers"]["X-Vincent-Stale"] == "0" and not r["body"]["meta"]["stale"]
    assert respond(payload, m["as_of_ms"] + 1000, f'"{m["etag"]}"')["status"] == 304
    s = respond(payload, m["stale_after_ms"] + 1, f'"{m["etag"]}"')
    assert s["status"] == 200 and s["body"]["meta"]["stale"] and "max-age=0" in s["headers"]["Cache-Control"]
    assert respond(None, 0)["status"] == 503


def test_token_hash_only():
    tok = "x" * 43
    h = hashlib.sha256(tok.encode()).hexdigest()
    assert token_ok(tok, h) and not token_ok(tok + "y", h) and not token_ok(None, h) and not token_ok(tok, None)
    assert not token_ok(tok, "short")


def test_endpoint(tmp_path, monkeypatch, report):
    f = tmp_path / "report.json"
    f.write_text(json.dumps(report))
    tok = "app-token-" + "z" * 40
    monkeypatch.setenv("VINCENT_APP_TOKEN_SHA256", hashlib.sha256(tok.encode()).hexdigest())
    monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(f))
    from vincent.quant.supervision import app_api
    monkeypatch.setattr(app_api, "_now_ms", lambda: report["snapshot"]["as_of_ms"] + 60_000)  # clock-independent
    app_api.FAILURES.clear()
    app = FastAPI()
    app.include_router(router)
    c = TestClient(app)
    assert c.get(PATH).status_code == 401
    assert c.get(PATH, headers={"Authorization": "Bearer wrong"}).status_code == 401
    r = c.get(PATH, headers={"Authorization": f"Bearer {tok}"})
    assert r.status_code == 200 and r.json()["meta"]["contract"] == CONTRACT
    assert r.headers["cache-control"].startswith("private")
    for m in ("post", "put", "patch", "delete"):
        assert getattr(c, m)(PATH, headers={"Authorization": f"Bearer {tok}"}).status_code == 405
    monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(tmp_path / "missing.json"))
    assert c.get(PATH, headers={"Authorization": f"Bearer {tok}"}).status_code == 503


def test_institutional_section_is_additive(report, payload):
    from tests.test_quant_institutional import BOOK, TICKS
    from vincent.quant.supervision.institutional import check
    inst = check(BOOK, TICKS, now_ms=1796792459000)
    p2 = build_payload(report, 1, institutional=inst)
    assert set(p2) - set(payload) == {"institutional_book"}
    assert p2["institutional_book"]["issues"][0]["code"] == "stale_book" and p2["institutional_book"]["verified"]
    assert p2["meta"]["etag"] != payload["meta"]["etag"]
