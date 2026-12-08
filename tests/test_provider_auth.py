"""Databricks HTTP 401/403 handling: credential hygiene, classification, authorization-aware routing,
OAuth M2M refresh and secret-free diagnostics. Runs against a local fake server (no real provider)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import orchestrator
from vincent.providers import databricks as dbx
from vincent.providers.diagnostics import diagnose

PAT = "dapi0123456789abcdef0123456789abcdef"
INVALID = {"error_code": "403", "message": "Invalid access token."}
DENIED = {"error_code": "PERMISSION_DENIED", "message": "User does not have permission 'CAN_QUERY' on this endpoint."}
IPBLOCK = {"error_code": "403", "message": "Source IP address: 203.0.113.9 is blocked by Databricks IP ACL for workspace: 1"}


class Fake:
    """Programmable Databricks + OpenAI-compatible fallback server."""

    def __init__(self):
        self.calls = []
        self.endpoint_rules = {}        # endpoint -> (status, body)
        self.default = (200, None)
        self.valid_tokens = {PAT}
        self.oauth_tokens = []
        self.me_email = "owner@example.com"

    def handle(self, h):
        auth = h.headers.get("Authorization", "")
        path = h.path
        n = int(h.headers.get("Content-Length") or 0)
        body = h.rfile.read(n) if n else b""
        self.calls.append((h.command, path, auth))
        if path == "/oidc/v1/token":
            tok = f"oauth-token-{len(self.oauth_tokens)}"
            self.oauth_tokens.append(tok)
            self.valid_tokens.add(tok)
            return 200, {"access_token": tok, "expires_in": 3600, "token_type": "Bearer"}
        if path == "/fallback/chat":
            return 200, {"choices": [{"message": {"content": "fallback answer"}}],
                         "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
        token = auth.removeprefix("Bearer ")
        if token not in self.valid_tokens:
            return 403, INVALID
        if path == "/api/2.0/preview/scim/v2/Me":
            return 200, {"userName": self.me_email, "schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"]}
        if path == "/api/2.0/serving-endpoints":
            return 200, {"endpoints": [{"name": "ep-ok"}, {"name": "ep-denied"}]}
        if path.startswith("/api/2.0/serving-endpoints/"):
            name = path.rsplit("/", 1)[1]
            st, b = self.endpoint_rules.get(name, self.default)
            if st != 200:
                return st, b
            return 200, {"name": name, "id": "id-" + name, "state": {"ready": "READY"}}
        if path.startswith("/api/2.0/permissions/"):
            return 200, {"access_control_list": [{"all_permissions": [{"permission_level": "CAN_QUERY"}]}]}
        if path.startswith("/serving-endpoints/") and path.endswith("/invocations"):
            name = path.split("/")[2]
            st, b = self.endpoint_rules.get(name, self.default)
            if st != 200:
                return st, b
            return 200, {"choices": [{"message": {"content": f"answer from {name}"}}],
                         "usage": {"prompt_tokens": 3, "completion_tokens": 2}}
        return 404, {"error_code": "NOT_FOUND"}


@pytest.fixture
def fake(monkeypatch):
    f = Fake()

    class H(BaseHTTPRequestHandler):
        def _go(self):
            st, b = f.handle(self)
            raw = json.dumps(b).encode()
            self.send_response(st)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_GET = do_POST = _go

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    f.host = f"http://127.0.0.1:{srv.server_address[1]}"
    for k in ("DATABRICKS_CLIENT_ID", "DATABRICKS_CLIENT_SECRET", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DATABRICKS_HOST", f.host)
    monkeypatch.setenv("DATABRICKS_TOKEN", PAT)
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFAKEFAKEFAKEFAKEFAKEFAKE")
    monkeypatch.setitem(orchestrator.PROVIDERS["gemini"], "url", f.host + "/fallback/chat")
    orchestrator.AUTH_BREAKER.reset()
    orchestrator.DBX_CREDS.invalidate()
    yield f
    orchestrator.AUTH_BREAKER.reset()
    orchestrator.DBX_CREDS.invalidate()
    srv.shutdown()


def dbx_invocations(f):
    return [c for c in f.calls if c[1].endswith("/invocations")]


# ---------------------------------------------------------------- credential hygiene
@pytest.mark.parametrize("raw,issue", [
    (PAT + "\n", "surrounding_whitespace"), (f'"{PAT}"', "surrounding_quotes"),
    ("Bearer " + PAT, "bearer_prefix_included"), (PAT[:10] + "\r\n" + PAT[10:], "embedded_whitespace"),
])
def test_token_copy_paste_defects_are_repaired_and_reported(raw, issue):
    tok, issues = dbx.normalize_token(raw)
    assert tok == PAT and issue in issues
    fp = dbx.fingerprint(tok)
    assert PAT not in json.dumps(fp) and fp["pat_prefix"] and fp["length"] == len(PAT)


@pytest.mark.parametrize("host,ok", [
    ("https://dbc-1a2b.cloud.databricks.com", True), ("dbc-1a2b.cloud.databricks.com", True),
    ("https://adb-123.4.azuredatabricks.net/", True), ("https://databricks.com", False),
    ("https://accounts.cloud.databricks.com", False), ("https://dbc-1a2b.cloud.databricks.com/?o=123", False),
    ("https://dbc-1a2b.cloud.databricks.com/serving-endpoints", False), ("http://dbc-1a2b.cloud.databricks.com", False),
    ("", False),
])
def test_host_validation(host, ok):
    assert (dbx.host_problem(host) is None) is ok


@pytest.mark.parametrize("status,body,scope,reason", [
    (403, INVALID, "provider", "invalid_token"),
    (401, {"message": "Token is expired"}, "provider", "token_expired"),
    (403, IPBLOCK, "provider", "ip_blocked"),
    (403, DENIED, "endpoint", "endpoint_permission_denied"),
    (403, {"message": "Foundation Model APIs are not enabled for this workspace"}, "provider",
     "workspace_feature_unavailable"),
    (403, {}, "endpoint", "forbidden_unclassified"),
])
def test_classification(status, body, scope, reason):
    f = dbx.classify_auth_error(status, json.dumps(body))
    assert (f.scope, f.reason) == (scope, reason)


# ---------------------------------------------------------------- routing
def test_invalid_token_trips_provider_breaker_and_routes_to_fallback(fake):
    fake.valid_tokens = set()       # every Databricks request -> 403 Invalid access token
    for _ in range(3):
        got = orchestrator._try_chain(["llama_70b", "gpt_120b", "gemini_flash"], [{"role": "user", "content": "hi"}],
                                      64, 0.1, orchestrator.Deadline(20), [])
        assert got == ("gemini_flash", "fallback answer")
    # one network round trip to Databricks in total; later calls skip it instantly
    assert len(dbx_invocations(fake)) == 1
    snap = orchestrator.AUTH_BREAKER.snapshot()
    assert snap["providers"]["databricks"]["reason"] == "invalid_token"
    assert not any(orchestrator.REGISTRY[k]["provider"] == "databricks" for k in orchestrator.available_models())


def test_endpoint_permission_denied_only_skips_that_endpoint(fake):
    denied = orchestrator.REGISTRY["llama_70b"]["id"]
    fake.endpoint_rules[denied] = (403, DENIED)
    attempts = []
    got = orchestrator._try_chain(["llama_70b", "gpt_120b"], [{"role": "user", "content": "hi"}], 64, 0.1,
                                  orchestrator.Deadline(20), attempts)
    assert got[0] == "gpt_120b"
    assert "llama_70b" not in orchestrator.available_models() and "gpt_120b" in orchestrator.available_models()
    assert "databricks" not in orchestrator.AUTH_BREAKER.snapshot()["providers"]


def test_unclassified_403_on_two_endpoints_escalates_to_provider(fake):
    fake.default = (403, {})
    got = orchestrator._try_chain(["llama_70b", "gpt_120b", "llama4", "gemini_flash"],
                                  [{"role": "user", "content": "hi"}], 64, 0.1, orchestrator.Deadline(20), [])
    assert got[0] == "gemini_flash"
    assert len(dbx_invocations(fake)) == 2
    assert "databricks" in orchestrator.AUTH_BREAKER.snapshot()["providers"]


def test_success_clears_breaker_and_messy_token_still_authenticates(fake, monkeypatch):
    monkeypatch.setenv("DATABRICKS_TOKEN", f'  "Bearer {PAT}"\n')
    assert orchestrator.call_model("gpt_20b", [{"role": "user", "content": "hi"}], max_tokens=64) .startswith("answer")


def test_all_providers_denied_gives_actionable_error_without_secrets(fake, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY")
    fake.valid_tokens = set()
    with pytest.raises(orchestrator.ModelError):
        orchestrator.call_model("gpt_20b", [{"role": "user", "content": "hi"}], max_tokens=64)
    with pytest.raises(orchestrator.ModelError) as e:
        orchestrator.chat("hello", autosave=False, time_budget_s=10)
    assert "authorization failed" in str(e.value) and "invalid_token" in str(e.value) and PAT not in str(e.value)


# ---------------------------------------------------------------- OAuth M2M
def test_oauth_m2m_mints_caches_and_refreshes_once_on_rejection(fake, monkeypatch):
    monkeypatch.delenv("DATABRICKS_TOKEN")
    monkeypatch.setenv("DATABRICKS_CLIENT_ID", "sp-client")
    monkeypatch.setenv("DATABRICKS_CLIENT_SECRET", "dose0123456789abcdef0123456789")
    assert orchestrator.DBX_CREDS.source == "oauth_m2m"
    msgs = [{"role": "user", "content": "hi"}]
    orchestrator.call_model("gpt_20b", msgs, max_tokens=64)
    orchestrator.call_model("gpt_20b", msgs, max_tokens=64)
    assert len(fake.oauth_tokens) == 1                       # cached
    fake.valid_tokens.discard(fake.oauth_tokens[0])          # revoked/expired server-side
    assert orchestrator.call_model("gpt_20b", msgs, max_tokens=64).startswith("answer")
    assert len(fake.oauth_tokens) == 2                       # refreshed exactly once
    assert not orchestrator.AUTH_BREAKER.snapshot()["providers"]


# ---------------------------------------------------------------- diagnostics
def _env(fake, **kw):
    e = {"DATABRICKS_HOST": fake.host, "DATABRICKS_TOKEN": PAT, "GEMINI_API_KEY": "AIzaFAKEFAKEFAKEFAKEFAKEFAKE"}
    e.update(kw)
    return e


def test_diagnostics_probe_reports_rejected_token_without_leaking(fake):
    fake.valid_tokens = set()
    rep = diagnose(_env(fake, DATABRICKS_TOKEN=PAT + "\n"), ["ep-ok"], probe=True)
    text = json.dumps(rep)
    assert rep["verdict"]["status"] == "credential_rejected" and rep["verdict"]["reason"] == "invalid_token"
    assert any(f["code"] == "token_surrounding_whitespace" for f in rep["findings"])
    assert PAT not in text and "AIzaFAKE" not in text
    assert not dbx_invocations(fake)                         # probe never invokes a model


def test_diagnostics_probe_endpoint_level(fake):
    fake.endpoint_rules["ep-denied"] = (403, DENIED)
    fake.endpoint_rules["ep-gone"] = (404, {"error_code": "RESOURCE_DOES_NOT_EXIST"})
    rep = diagnose(_env(fake), ["ep-ok", "ep-denied", "ep-gone"], probe=True)
    text = json.dumps(rep)
    assert rep["identity"]["ok"] and fake.me_email not in text and PAT not in text
    rows = {r["endpoint"]: r for r in rep["endpoint_checks"]}
    assert rows["ep-ok"]["ready"] == "READY" and rows["ep-ok"]["permission_levels_seen"] == ["CAN_QUERY"]
    assert rows["ep-denied"]["reason"] == "endpoint_permission_denied"
    assert rows["ep-gone"]["reason"] == "endpoint_not_found"
    assert rep["verdict"] == {"status": "partial", "denied": ["ep-denied"], "missing": ["ep-gone"]}


def test_diagnostics_invoke_requires_paid_authorization(fake):
    rep = diagnose(_env(fake), ["ep-ok"], invoke=True)
    assert any(f["code"] == "invoke_refused" for f in rep["findings"]) and not dbx_invocations(fake)
    rep = diagnose(_env(fake), ["ep-ok"], invoke=True, allow_paid=True)
    assert len(dbx_invocations(fake)) == 1 and rep["endpoint_checks"][0]["invoke_status"] == 200


def test_diagnostics_static_flags_account_console_host():
    rep = diagnose({"DATABRICKS_HOST": "https://accounts.cloud.databricks.com", "DATABRICKS_TOKEN": PAT}, ["x"])
    assert rep["verdict"]["status"] == "misconfigured" and "host_invalid" in rep["verdict"]["config_errors"]


def test_api_diagnostics_requires_configured_key(fake, monkeypatch):
    from fastapi.testclient import TestClient
    import api.index as api
    monkeypatch.delenv("VINCENT_API_KEY", raising=False)
    monkeypatch.setenv("VINCENT_ALLOW_ANONYMOUS", "1")
    c = TestClient(api.app)
    assert c.get("/api/diagnostics/providers").status_code == 403
    monkeypatch.delenv("VINCENT_ALLOW_ANONYMOUS")
    monkeypatch.setenv("VINCENT_API_KEY", "k" * 32)
    assert c.get("/api/diagnostics/providers").status_code == 401
    r = c.get("/api/diagnostics/providers?probe=true", headers={"X-Vincent-Key": "k" * 32})
    assert r.status_code == 200 and PAT not in r.text and "AIzaFAKE" not in r.text
    assert r.json()["identity"]["ok"] and not dbx_invocations(fake)


def test_cli_decodes_vercel_env_pull_and_never_prints_secrets(tmp_path, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("pdiag", "scripts/provider_diagnostics.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    p = tmp_path / ".env.vercel"
    p.write_text(f'DATABRICKS_HOST="https://dbc-1a2b.cloud.databricks.com"\nDATABRICKS_TOKEN="{PAT}\\n"\n'
                 'GEMINI_API_KEY="AIzaFAKEFAKEFAKEFAKEFAKEFAKE"\n')
    env = m.read_env_file(p)
    assert env["DATABRICKS_TOKEN"] == PAT + "\n"
    assert m.main(["--env-file", str(p)]) == 0
    out = capsys.readouterr().out
    rep = json.loads(out)
    assert [f["code"] for f in rep["findings"]] == ["token_surrounding_whitespace"]
    assert PAT not in out and "AIzaFAKE" not in out
