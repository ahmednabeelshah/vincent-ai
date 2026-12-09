"""GET /v1/rupaiyya/advisory through the real Vincent API app (api/index.py), with the real 2026-12-09 export.

Covers auth (hash-only app token, independent of VINCENT_API_KEY), lockout and rate limiting, freshness policy,
missing/corrupt/invalid reports, JSON Schema validity (draft 2020-12, cross-checked against ``jsonschema``),
ETag/304, Vary/Cache-Control, method handling, contract negotiation, advisory-only and identifier-free bodies,
the deterministic golden example, the browser/CORS boundary, and adversarial inputs (timing-safe compare,
header injection, oversized If-None-Match, path traversal attempts).
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import os
import re

import pytest
from fastapi.testclient import TestClient

from api import index as api
from vincent import http_auth
from vincent.quant.supervision import app_api, contract, contract_schema, supervise
from vincent.quant.supervision.contract import CONTRACT, FORBIDDEN_KEYS
from vincent.quant.supervision.contract_schema import (GOLDEN_EXPORT, GOLDEN_GENERATED_AT_MS, GOLDEN_MANIFEST,
                                                       GOLDEN_PATH, GOLDEN_SERVED_AT_MS, SCHEMA_PATH, REPORT_SCHEMA,
                                                       render, render_golden, response_schema, validate)
from vincent.quant.supervision.ingest import load_export_file

PATH = app_api.PATH
TOKEN = "Qm9vdHN0cmFwLXRva2VuLWZvci10ZXN0cy1vbmx5LTI1Ni1iaXQ"   # 51 base64url chars, test-only
TOKEN_SHA = hashlib.sha256(TOKEN.encode()).hexdigest()
AUTH = {"Authorization": f"Bearer {TOKEN}"}
AS_OF = 1796792459000


@pytest.fixture(scope="module")
def report():
    return supervise(load_export_file(str(GOLDEN_EXPORT), str(GOLDEN_MANIFEST)), check_pins=False)


def _write(path, report, mtime_ms=GOLDEN_GENERATED_AT_MS):
    path.write_text(json.dumps(report), encoding="utf-8")
    os.utime(path, (mtime_ms / 1000, mtime_ms / 1000))
    return path


@pytest.fixture
def clock(monkeypatch):
    now = {"ms": AS_OF + 60_000}
    monkeypatch.setattr(app_api, "_now_ms", lambda: now["ms"])
    return now


@pytest.fixture(autouse=True)
def env(monkeypatch, tmp_path, report, clock):
    monkeypatch.delenv("VINCENT_API_KEY", raising=False)
    monkeypatch.delenv("VINCENT_ALLOW_ANONYMOUS", raising=False)
    monkeypatch.delenv("VINCENT_ADVISORY_EXPIRE_S", raising=False)
    monkeypatch.setenv("VINCENT_APP_TOKEN_SHA256", TOKEN_SHA)
    monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(_write(tmp_path / "report.json", report)))
    http_auth._fails.clear()
    for w in (app_api.FAILURES, app_api.REQUESTS):
        w.clear()
        monkeypatch.setattr(w, "clock", w.clock)
    app_api._cache.clear()
    yield
    for w in (app_api.FAILURES, app_api.REQUESTS):
        w.clear()
    app_api._cache.clear()


@pytest.fixture
def c():
    return TestClient(api.app)


def _code(r):
    body = r.json()
    assert set(body) == {"error"} and set(body["error"]) == {"code", "message"}, body
    assert r.headers["cache-control"] == "no-store"
    assert "Traceback" not in r.text and "File \"" not in r.text
    return body["error"]["code"]


def _keys(obj, acc=None):
    acc = set() if acc is None else acc
    if isinstance(obj, dict):
        for k, v in obj.items():
            acc.add(k)
            _keys(v, acc)
    elif isinstance(obj, list):
        for v in obj:
            _keys(v, acc)
    return acc


def _raw(method, path, headers, query=b""):
    """Drive the ASGI app directly with raw header bytes (httpx refuses to send malformed headers)."""
    msgs = []

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(m):
        msgs.append(m)

    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
             "path": path, "raw_path": path.encode(), "query_string": query, "root_path": "", "headers": headers,
             "client": ("203.0.113.7", 4711), "server": ("testserver", 80)}
    asyncio.run(api.app(scope, receive, send))
    start = next(m for m in msgs if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in msgs if m["type"] == "http.response.body")
    return start["status"], [(k.decode("latin-1").lower(), v.decode("latin-1")) for k, v in start["headers"]], body


# --- mounting ---------------------------------------------------------------------------------------------------

def test_mounted_on_real_app_with_boundary_outermost():
    assert any(getattr(r, "path", None) == PATH or getattr(r, "original_router", None) is app_api.router
               for r in api.app.routes)                                 # FastAPI >= 0.16x wraps included routers
    assert api.app.url_path_for("advisory") == PATH
    assert api.app.user_middleware[0].cls is app_api.AdvisoryBoundaryMiddleware


def test_existing_routes_unaffected(c):
    assert c.get("/health").status_code == 200
    assert c.get("/api/models").status_code == 503                    # still fail-closed without VINCENT_API_KEY
    pre = c.options("/api/chat", headers={"Origin": "https://app.example", "Access-Control-Request-Method": "POST"})
    assert pre.status_code == 200 and pre.headers["access-control-allow-origin"] == "*"   # app CORS untouched
    assert c.get("/health", headers={"Origin": "https://app.example"}).headers["access-control-allow-origin"] == "*"


# --- authentication -----------------------------------------------------------------------------------------------

def test_auth_matrix(c):
    r = c.get(PATH)
    assert r.status_code == 401 and _code(r) == "unauthorized" and r.headers["www-authenticate"].startswith("Bearer")
    for h in ({"Authorization": "Bearer " + "A" * 51}, {"Authorization": "Bearer short"},
              {"Authorization": f"Basic {TOKEN}"}, {"Authorization": TOKEN}, {"X-Vincent-Key": TOKEN},
              {"Authorization": f"Bearer {TOKEN}x"}, {"Authorization": f"Bearer {TOKEN_SHA}"}):
        r = c.get(PATH, headers=h)
        assert r.status_code == 401 and _code(r) == "unauthorized", h
        assert TOKEN not in r.text
    app_api.FAILURES.clear()
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 200 and r.json()["meta"]["contract"] == CONTRACT
    assert c.get(PATH, headers={"Authorization": f"bearer {TOKEN}"}).status_code == 200


def test_independent_of_vincent_api_key_and_anonymous_mode(c, monkeypatch):
    chat_key = "C" * 48
    monkeypatch.setenv("VINCENT_API_KEY", chat_key)
    monkeypatch.setenv("VINCENT_ALLOW_ANONYMOUS", "1")
    assert c.get(PATH).status_code == 401
    assert c.get(PATH, headers={"Authorization": f"Bearer {chat_key}"}).status_code == 401
    assert c.get(PATH, headers={"X-Vincent-Key": chat_key}).status_code == 401
    assert c.get(PATH, headers=AUTH).status_code == 200
    assert c.get("/api/models", headers=AUTH).status_code == 401      # the app token opens nothing else


def test_not_configured_is_503_not_open(c, monkeypatch):
    monkeypatch.delenv("VINCENT_APP_TOKEN_SHA256")
    assert _code(c.get(PATH, headers=AUTH)) == "not_configured"
    monkeypatch.setenv("VINCENT_APP_TOKEN_SHA256", TOKEN)            # a raw token instead of its hash
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 503 and _code(r) == "not_configured"


def test_lockout_after_failed_tokens(c):
    t = {"now": 1000.0}
    app_api.FAILURES.clock = lambda: t["now"]
    for _ in range(app_api.FAIL_LIMIT):
        assert c.get(PATH, headers={"Authorization": "Bearer " + "B" * 60}).status_code == 401
    r = c.get(PATH, headers=AUTH)                                      # locked out even with the right token
    assert r.status_code == 429 and _code(r) == "too_many_failed_attempts" and int(r.headers["retry-after"]) >= 1
    assert http_auth._fails == {}                                     # separate from the chat API's counters
    t["now"] += app_api.FAIL_WINDOW_S + 1
    assert c.get(PATH, headers=AUTH).status_code == 200
    for _ in range(app_api.FAIL_LIMIT - 1):                            # success resets the counter
        c.get(PATH, headers={"Authorization": "Bearer " + "B" * 60})
    assert c.get(PATH, headers=AUTH).status_code == 200


def test_chat_key_lockout_does_not_lock_advisory(c, monkeypatch):
    monkeypatch.setenv("VINCENT_API_KEY", "s3cret")
    for _ in range(http_auth.FAIL_LIMIT + 1):
        c.get("/api/models", headers={"X-Vincent-Key": "bad"})
    assert c.get("/api/models", headers={"X-Vincent-Key": "s3cret"}).status_code == 429
    assert c.get(PATH, headers=AUTH).status_code == 200


def test_rate_limit(c, monkeypatch):
    monkeypatch.setattr(app_api.REQUESTS, "limit", 3)
    assert [c.get(PATH, headers=AUTH).status_code for _ in range(3)] == [200, 200, 200]
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 429 and _code(r) == "rate_limited" and "retry-after" in r.headers


# --- caching, freshness --------------------------------------------------------------------------------------------

def test_fresh_response_headers(c):
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 200
    h = r.headers
    assert h["cache-control"] == "private, max-age=300"
    assert {v.strip() for v in h["vary"].split(",")} >= {"Authorization", "Accept", "X-Vincent-Contract"}
    assert re.fullmatch(r'W/"[0-9a-f]{32}"', h["etag"]) and h["etag"][3:-1] == r.json()["meta"]["etag"]
    assert h["content-type"] == "application/json; charset=utf-8" and h["x-content-type-options"] == "nosniff"
    assert h["x-vincent-contract"] == CONTRACT and h["x-vincent-stale"] == "0"
    m = r.json()["meta"]
    assert m["stale"] is False and m["served_at_ms"] == AS_OF + 60_000 and m["age_ms"] == 60_000
    assert "access-control-allow-origin" not in h


def test_etag_304(c):
    etag = c.get(PATH, headers=AUTH).headers["etag"]
    bare = etag[3:-1]
    for inm in (etag, f'"{bare}"', bare, f'"{"0" * 32}", {etag}', "*"):
        r = c.get(PATH, headers={**AUTH, "If-None-Match": inm})
        assert r.status_code == 304 and r.content == b"", inm
        assert r.headers["etag"] == etag and r.headers["cache-control"].startswith("private")
        assert "Authorization" in r.headers["vary"]
    assert c.get(PATH, headers={**AUTH, "If-None-Match": '"' + "0" * 32 + '"'}).status_code == 200
    assert c.get(PATH, headers={"If-None-Match": etag}).status_code == 401      # 304 never bypasses auth


def test_stale_is_200_with_flag_and_never_304(c, clock, report):
    stale_after = AS_OF + contract.STALE_AFTER_MS
    clock["ms"] = stale_after + 1
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 200 and r.json()["meta"]["stale"] is True
    assert r.headers["x-vincent-stale"] == "1" and r.headers["cache-control"] == "private, max-age=0"
    assert c.get(PATH, headers={**AUTH, "If-None-Match": r.headers["etag"]}).status_code == 200
    assert validate(r.json(), response_schema()) == []


def test_expired_and_future_reports(c, clock, monkeypatch):
    clock["ms"] = AS_OF + app_api.DEFAULT_EXPIRE_S * 1000
    assert c.get(PATH, headers=AUTH).status_code == 200                # exactly at the limit: still served (stale)
    clock["ms"] += 1
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 503 and _code(r) == "report_expired"
    monkeypatch.setenv("VINCENT_ADVISORY_EXPIRE_S", str(10 * 24 * 3600))
    assert c.get(PATH, headers=AUTH).status_code == 200
    monkeypatch.setenv("VINCENT_ADVISORY_EXPIRE_S", "1")               # clamped up to 15 min
    clock["ms"] = AS_OF + 14 * 60_000
    assert c.get(PATH, headers=AUTH).status_code == 200
    monkeypatch.setenv("VINCENT_ADVISORY_EXPIRE_S", "nonsense")         # falls back to the default
    assert c.get(PATH, headers=AUTH).status_code == 200
    clock["ms"] = AS_OF - app_api.FUTURE_SKEW_MS - 1
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 503 and _code(r) == "report_invalid"


# --- report problems -------------------------------------------------------------------------------------------------

def test_missing_corrupt_and_invalid_reports(c, monkeypatch, tmp_path, report):
    cases = {}
    monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(tmp_path / "missing.json"))
    cases["missing"] = (c.get(PATH, headers=AUTH), "no_report_available")
    monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(tmp_path))                       # a directory
    cases["dir"] = (c.get(PATH, headers=AUTH), "no_report_available")
    monkeypatch.setenv("VINCENT_ADVISORY_REPORT", "")
    cases["unset"] = (c.get(PATH, headers=AUTH), "no_report_available")
    bad = tmp_path / "bad.json"
    for name, raw, code in (("truncated", json.dumps(report)[:5000].encode(), "report_corrupt"),
                            ("binary", b"\xff\xfe\x00garbage", "report_corrupt"),
                            ("deep", b"[" * 100_000 + b"]" * 100_000, "report_corrupt"),
                            ("empty", b"", "report_corrupt"),
                            ("array", b"[]", "report_invalid"),
                            ("nan", json.dumps(report).replace('"as_of_ms": 1796792459000', '"as_of_ms": NaN').encode(),
                             "report_invalid")):
        bad.write_bytes(raw)
        os.utime(bad, (len(cases), len(cases)))                                       # defeat the cache
        monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(bad))
        cases[name] = (c.get(PATH, headers=AUTH), code)
    for name, mutate in (("no_recs", lambda r: r.pop("recommendations")),
                         ("cap_true", lambda r: r["capabilities"].__setitem__("place_orders", True)),
                         ("boundary", lambda r: r.__setitem__("boundary", "autonomous")),
                         ("bad_sha", lambda r: r["snapshot"].__setitem__("sha256", "zz")),
                         ("bad_severity", lambda r: r["recommendations"][0].__setitem__("severity", "urgent")),
                         ("str_as_of", lambda r: r["snapshot"].__setitem__("as_of_ms", "1796792459000"))):
        rep = copy.deepcopy(report)
        mutate(rep)
        f = _write(tmp_path / f"{name}.json", rep)
        monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(f))
        cases[name] = (c.get(PATH, headers=AUTH), "report_invalid")
    for name, (r, code) in cases.items():
        assert r.status_code == 503 and _code(r) == code, name


def test_size_limits(c, monkeypatch):
    limit = app_api.MAX_REPORT_BYTES
    monkeypatch.setattr(app_api, "MAX_REPORT_BYTES", 1024)
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 503 and _code(r) == "report_too_large"
    monkeypatch.setattr(app_api, "MAX_REPORT_BYTES", limit)
    monkeypatch.setattr(app_api, "MAX_PAYLOAD_BYTES", 2048)
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 503 and _code(r) == "payload_too_large"
    monkeypatch.setattr(app_api, "MAX_PAYLOAD_BYTES", 256 * 1024)
    assert len(c.get(PATH, headers=AUTH).content) < app_api.MAX_PAYLOAD_BYTES


def test_unexpected_exception_is_500_envelope(c, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("secret internal detail /srv/path")
    monkeypatch.setattr(app_api, "build_payload", boom)
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 500 and _code(r) == "internal_error" and "secret" not in r.text and "/srv" not in r.text


def test_report_cache_follows_file_changes(c, tmp_path, monkeypatch, report):
    first = c.get(PATH, headers=AUTH).json()["meta"]["etag"]
    rep = copy.deepcopy(report)
    rep["recommendations"] = rep["recommendations"][:1]
    _write(tmp_path / "report.json", rep, mtime_ms=GOLDEN_GENERATED_AT_MS + 5000)
    second = c.get(PATH, headers=AUTH).json()
    assert second["meta"]["etag"] != first and len(second["risk_warnings"]) == 1


# --- schema, advisory boundary, identifiers -----------------------------------------------------------------------

def test_schema_file_is_generated_and_valid_2020_12():
    assert SCHEMA_PATH.read_text(encoding="utf-8") == render()
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema" and schema["title"] == CONTRACT
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator.check_schema(schema)


def test_served_body_valid_against_schema(c):
    body = c.get(PATH, headers=AUTH).json()
    assert validate(body, response_schema()) == []
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(response_schema()).validate(body)


def _mutants(body):
    def m(f):
        b = copy.deepcopy(body)
        f(b)
        return b
    yield "extra top key", m(lambda b: b.__setitem__("orders", []))
    yield "capability true", m(lambda b: b["meta"]["capabilities"].__setitem__("place_orders", True))
    yield "wrong contract", m(lambda b: b["meta"].__setitem__("contract", "vincent.rupaiyya.advisory/v2"))
    yield "boundary", m(lambda b: b["meta"].__setitem__("boundary", "execute"))
    yield "number not string", m(lambda b: b["portfolio"]["figures"][0].__setitem__("value", 0.1))
    yield "bool as int", m(lambda b: b["portfolio"].__setitem__("blind_positions", True))
    yield "severity", m(lambda b: b["risk_warnings"][0].__setitem__("severity", "urgent"))
    yield "missing meta.etag", m(lambda b: b["meta"].pop("etag"))
    yield "extra warning key", m(lambda b: b["risk_warnings"][0].__setitem__("quantity", "1"))
    yield "too many warnings", m(lambda b: b.__setitem__("risk_warnings", b["risk_warnings"] * 10))
    yield "negative count", m(lambda b: b["execution_quality"]["counts"].__setitem__("positions", -1))
    yield "bad etag", m(lambda b: b["meta"].__setitem__("etag", "XYZ"))
    yield "evidence extra", m(lambda b: b["risk_warnings"][0]["evidence"][0].__setitem__("user", "u"))


def test_minimal_validator_agrees_with_jsonschema(c):
    jsonschema = pytest.importorskip("jsonschema")
    body = c.get(PATH, headers=AUTH).json()
    v = jsonschema.Draft202012Validator(response_schema())
    for name, mutant in _mutants(body):
        assert validate(mutant, response_schema()), name
        assert not v.is_valid(mutant), name
    report_v = jsonschema.Draft202012Validator(REPORT_SCHEMA)
    assert report_v.is_valid(json.loads(open(os.environ["VINCENT_ADVISORY_REPORT"]).read()))


def test_advisory_only_body(c):
    body = c.get(PATH, headers=AUTH).json()
    keys = _keys(dict(body, meta={k: v for k, v in body["meta"].items() if k != "capabilities"}))
    assert not keys & FORBIDDEN_KEYS
    assert not {k for k in keys if re.search(r"order|qty|quantit|leverage|param|sizing|execute|action", k, re.I)}
    m = body["meta"]
    assert m["boundary"] == "advisory_only" and m["capabilities"] and not any(m["capabilities"].values())
    assert set(m["capabilities"]) == set(contract_schema.CAPABILITY_KEYS)


def test_no_pseudonyms_or_uids_in_body(c):
    text = c.get(PATH, headers=AUTH).text
    users = {line.split("|")[10] for line in GOLDEN_EXPORT.read_text(encoding="utf-8").splitlines() if line.strip()}
    assert users and all(len(u) == 12 for u in users)
    assert not [u for u in users if u in text]
    assert "anon-" not in text and not re.search(r"u_[0-9a-f]{16}", text) and "firebase" not in text.lower()


def test_identifier_leak_is_refused_server_side(c, tmp_path, monkeypatch, report):
    for leak in ("anon-0123456789ab", "pos u_0123456789abcdef"):
        rep = copy.deepcopy(report)
        rep["recommendations"][0]["finding"] = f"leaked {leak}"
        monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(_write(tmp_path / f"leak{len(leak)}.json", rep)))
        r = c.get(PATH, headers=AUTH)
        assert r.status_code == 503 and _code(r) == "payload_invalid" and leak not in r.text


def test_utf8_round_trip(c, tmp_path, monkeypatch, report):
    rep = copy.deepcopy(report)
    rep["recommendations"][0]["finding"] = "Expectancy −0.31 R × 232 trades — ünïcødé ✓"
    monkeypatch.setenv("VINCENT_ADVISORY_REPORT", str(_write(tmp_path / "utf8.json", rep)))
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 200 and r.headers["content-type"].endswith("charset=utf-8")
    assert "−0.31 R × 232 trades — ünïcødé ✓".encode("utf-8") in r.content
    assert json.loads(r.content.decode("utf-8"))["risk_warnings"][0]["explanation"].endswith("✓")


def test_golden_example_is_deterministic_and_served(c, clock):
    assert GOLDEN_PATH.read_text(encoding="utf-8") == render_golden()
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    clock["ms"] = GOLDEN_SERVED_AT_MS
    r = c.get(PATH, headers=AUTH)
    assert r.status_code == 200 and r.json() == golden
    assert r.headers["etag"] == f'W/"{golden["meta"]["etag"]}"'
    assert golden["meta"]["generated_at_ms"] == GOLDEN_GENERATED_AT_MS and golden["meta"]["stale"] is False
    assert golden["execution_quality"]["defects"]["entry_beyond_stop"] == 64
    sq = golden["signal_quality"]                      # 53 symbols no longer crowd out side / exit-reason segments
    dims = [s["dimension"] for s in sq["segments"]]
    assert len(dims) == 50 and dims.count("side") == 2 and dims.count("close_reason") == 3
    assert sq["segments_omitted"] == 8
    trades = [int(s["trades"]) for s in sq["segments"] if s["dimension"] == "symbol"]
    assert trades == sorted(trades, reverse=True)


# --- methods, negotiation ----------------------------------------------------------------------------------------------

def test_methods(c):
    get = c.get(PATH, headers=AUTH)
    for m in ("POST", "PUT", "PATCH", "DELETE", "TRACE"):
        r = c.request(m, PATH, headers=AUTH, content=b'{"order": "BUY"}')
        assert r.status_code == 405 and _code(r) == "method_not_allowed" and r.headers["allow"] == app_api.ALLOW, m
    r = c.options(PATH)
    assert r.status_code == 204 and r.headers["allow"] == app_api.ALLOW and "access-control-allow-origin" not in r.headers
    h = c.head(PATH, headers=AUTH)
    assert h.status_code == 200 and h.content == b"" and h.headers["content-length"] == str(len(get.content))
    assert h.headers["etag"] == get.headers["etag"] and h.headers["cache-control"] == get.headers["cache-control"]
    assert c.head(PATH).status_code == 401
    assert c.head(PATH, headers={**AUTH, "If-None-Match": get.headers["etag"]}).status_code == 304


def test_contract_negotiation(c):
    ok = [{"X-Vincent-Contract": v} for v in (CONTRACT, "v1", "1", "1.4", " v1 ")] + \
         [{"Accept": a} for a in ("application/json", "*/*", "application/*", "text/html, application/json;q=0.5")]
    for h in ok:
        r = c.get(PATH, headers={**AUTH, **h})
        assert r.status_code == 200 and r.headers["content-type"].startswith("application/json"), h
    for a in ("application/vnd.vincent.rupaiyya.advisory.v1+json", "application/vnd.vincent.rupaiyya.advisory+json; v=1"):
        r = c.get(PATH, headers={**AUTH, "Accept": a})
        assert r.status_code == 200 and r.headers["content-type"].startswith(
            "application/vnd.vincent.rupaiyya.advisory.v1+json"), a
    for h, status, code in (({"X-Vincent-Contract": "v2"}, 406, "unsupported_contract"),
                            ({"X-Vincent-Contract": "vincent.rupaiyya.advisory/v0"}, 406, "unsupported_contract"),
                            ({"X-Vincent-Contract": "vincent.other/v1"}, 400, "invalid_contract_header"),
                            ({"X-Vincent-Contract": "latest"}, 400, "invalid_contract_header"),
                            ({"Accept": "application/vnd.vincent.rupaiyya.advisory.v2+json"}, 406, "unsupported_contract"),
                            ({"Accept": "application/vnd.vincent.rupaiyya.advisory+json; v=3"}, 406, "unsupported_contract"),
                            ({"Accept": "text/html"}, 406, "not_acceptable"),
                            ({"Accept": "application/json;q=0"}, 406, "not_acceptable")):
        r = c.get(PATH, headers={**AUTH, **h})
        assert r.status_code == status and _code(r) == code, h
    assert c.get(PATH, headers={"X-Vincent-Contract": "v2"}).status_code == 401   # auth is checked first


# --- browser / CORS boundary ------------------------------------------------------------------------------------------

def test_not_exposed_to_browsers(c):
    r = c.get(PATH, headers={**AUTH, "Origin": "https://evil.example"})
    assert r.status_code == 403 and _code(r) == "browser_origin_not_allowed"
    assert not [k for k in r.headers if k.lower().startswith("access-control-")]
    pre = c.options(PATH, headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET",
                                   "Access-Control-Request-Headers": "authorization"})
    assert pre.status_code == 403 and "access-control-allow-origin" not in pre.headers
    assert c.get("/v1/rupaiyya/other", headers={"Origin": "https://evil.example"}).status_code == 403


# --- adversarial ------------------------------------------------------------------------------------------------------

def test_token_compare_is_constant_time_on_fixed_length_digests(c, monkeypatch):
    calls = []
    real = contract.hmac.compare_digest

    def spy(a, b):
        calls.append((a, b))
        return real(a, b)
    monkeypatch.setattr(contract.hmac, "compare_digest", spy)
    for tok in (TOKEN[:-1] + ("A" if TOKEN[-1] != "A" else "B"), "Z" * 43, "Z" * 128, TOKEN):
        c.get(PATH, headers={"Authorization": f"Bearer {tok}"})
    assert len(calls) == 4 and all(len(a) == len(b) == 64 for a, b in calls)
    assert all(TOKEN not in (a, b) for a, b in calls)                    # only digests are compared
    assert calls[-1][1] == TOKEN_SHA


def test_header_injection_is_inert():
    inj = b"Bearer " + TOKEN.encode() + b"\r\nSet-Cookie: pwned=1"
    status, headers, body = _raw("GET", PATH, [(b"authorization", inj)])
    assert status == 401 and not [h for h in headers if h[0] == "set-cookie"]
    good = [(b"authorization", f"Bearer {TOKEN}".encode())]
    for name in (b"x-vincent-contract", b"accept", b"if-none-match"):
        status, headers, body = _raw("GET", PATH, good + [(name, b"v1\r\nX-Injected: 1")])
        assert status in (200, 400, 406), name
        assert not [h for h in headers if h[0] in ("x-injected", "set-cookie")]
        assert b"X-Injected" not in body
    app_api.FAILURES.clear()


def test_huge_and_long_if_none_match(c):
    etag = c.get(PATH, headers=AUTH).headers["etag"]
    huge = ('"' + "f" * 32 + '", ') * 5000 + etag                          # ~190 kB, the match is at the end
    assert c.get(PATH, headers={**AUTH, "If-None-Match": huge}).status_code == 200
    many = ", ".join(['"' + "%032x" % i + '"' for i in range(40)] + [etag])   # under 2 kB but > 32 candidates
    assert len(many) <= contract.MAX_IF_NONE_MATCH
    assert c.get(PATH, headers={**AUTH, "If-None-Match": many}).status_code == 200
    assert c.get(PATH, headers={**AUTH, "If-None-Match": "W/\"\x7f\", ,,,"}).status_code == 200


def test_path_and_query_cannot_choose_the_report(c, monkeypatch):
    for q in ("path=../../etc/passwd", f"access_token={TOKEN}", "report=/etc/passwd"):
        r = c.get(f"{PATH}?{q}", headers=AUTH)
        assert r.status_code == 400 and _code(r) == "query_not_supported" and "root:" not in r.text
        assert TOKEN not in r.text
    status, _, body = _raw("GET", PATH + "/../../../etc/passwd", [(b"authorization", f"Bearer {TOKEN}".encode())])
    assert status == 404 and b"root:" not in body
    if os.path.exists("/etc/passwd"):                                       # operator misconfiguration
        monkeypatch.setenv("VINCENT_ADVISORY_REPORT", "/etc/passwd")
        r = c.get(PATH, headers=AUTH)
        assert r.status_code == 503 and _code(r) == "report_corrupt" and "root" not in r.text
    r = c.get(PATH, headers={**AUTH, "X-Vincent-Advisory-Report": "/etc/passwd"})
    assert "root:" not in r.text
