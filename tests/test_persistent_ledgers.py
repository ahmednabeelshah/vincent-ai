"""Persistent usage quotas, persistent run records and single-use approval tokens across processes and restarts."""
import json
import subprocess
import sys
import textwrap
import threading
from dataclasses import asdict
from pathlib import Path

import pytest

from vincent.improve import promotion as P
from vincent.security.signing import SigningKey
from vincent.serve.registry import RegistryError
from vincent.serve.usage import QuotaExceeded, SqliteUsageLedger, UsageLedger, ledger_from_env

ROOT = Path(__file__).resolve().parents[1]


def _procs(code: str, n: int, *args: str):
    """Start n Python processes (they wait for a go-file so they race) and return their stdouts."""
    script = textwrap.dedent(code)
    procs = [subprocess.Popen([sys.executable, "-c", script, *args], cwd=ROOT, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) for _ in range(n)]
    out = []
    for p in procs:
        o, e = p.communicate(timeout=120)
        assert p.returncode == 0, e
        out.append(o)
    return out


# ------------------------------------------------------------------ usage ledger
def test_env_selects_ledger(tmp_path, monkeypatch):
    monkeypatch.delenv("VINCENT_AGENT_USAGE_DB", raising=False)
    assert type(ledger_from_env()) is UsageLedger
    monkeypatch.setenv("VINCENT_AGENT_USAGE_DB", str(tmp_path / "u.db"))
    assert isinstance(ledger_from_env(), SqliteUsageLedger)


def test_restart_preserves_usage_and_quota(tmp_path):
    db = str(tmp_path / "u.db")
    a = SqliteUsageLedger(db, token_quota=100, run_quota=2, byte_quota=10_000)
    a.start_run("k")
    a.charge("k", prompt_tokens=60, completion_tokens=50, prompt_bytes=10, completion_bytes=5)
    del a
    b = SqliteUsageLedger(db, token_quota=100, run_quota=2, byte_quota=10_000)    # "restart"
    snap = b.snapshot("k")
    assert snap["runs"] == 1 and snap["total_tokens"] == 110 and snap["calls"] == 1 and snap["total_bytes"] == 15
    with pytest.raises(QuotaExceeded, match="token quota"):
        b.check("k")
    with pytest.raises(QuotaExceeded, match="token quota"):
        b.start_run("k")
    assert b.snapshot("other")["runs"] == 0


def test_concurrent_processes_cannot_overspend_run_quota(tmp_path):
    db = tmp_path / "u.db"
    SqliteUsageLedger(str(db), run_quota=25)
    go = tmp_path / "go"
    code = """
        import os, sys, time
        from vincent.serve.usage import QuotaExceeded, SqliteUsageLedger
        led = SqliteUsageLedger(sys.argv[1], run_quota=25, busy_timeout_s=60)
        while not os.path.exists(sys.argv[2]):
            time.sleep(0.005)
        ok = 0
        for _ in range(20):
            try:
                led.start_run("shared")
                ok += 1
            except QuotaExceeded:
                pass
        print(ok)
    """
    threading.Timer(1.5, go.touch).start()
    wins = sum(int(o) for o in _procs(code, 6, str(db), str(go)))
    assert wins == 25                                  # 120 attempts, exactly the quota granted
    assert SqliteUsageLedger(str(db), run_quota=25).snapshot("shared")["runs"] == 25


def test_concurrent_charges_are_not_lost(tmp_path):
    db = tmp_path / "u.db"
    SqliteUsageLedger(str(db))
    code = """
        import sys
        from vincent.serve.usage import SqliteUsageLedger
        led = SqliteUsageLedger(sys.argv[1], busy_timeout_s=60)
        for _ in range(50):
            led.charge("k", prompt_tokens=1, completion_tokens=2)
    """
    _procs(code, 4, str(db))
    snap = SqliteUsageLedger(str(db)).snapshot("k")
    assert snap["calls"] == 200 and snap["total_tokens"] == 600


def test_run_records_persist(tmp_path):
    db = str(tmp_path / "u.db")
    SqliteUsageLedger(db).save_run({"id": "run-1", "_key": "k", "status": "passed", "patch": "p"})
    assert SqliteUsageLedger(db).load_run("run-1")["status"] == "passed"
    assert SqliteUsageLedger(db).load_run("run-2") is None


# ------------------------------------------------------------------ approval ledger
def _promo():
    from tests.test_crossseed_promotion import _evidence, _reg, _tok
    return _evidence, _reg, _tok


def test_non_test_promotion_fails_closed_without_ledger(monkeypatch):
    monkeypatch.delenv(P.LEDGER_ENV, raising=False)
    _evidence, _reg, _tok = _promo()
    r, ev = _reg(), _evidence()
    r.promotion_policy.memory_ledger = False
    with pytest.raises(RegistryError, match="VINCENT_PROMOTION_LEDGER is not configured"):
        r.promote("m", "v2", evidence=ev, approval=_tok(ev))
    assert r.resolve("m")[1] == "v1"
    assert P.PromotionPolicy.from_spec({"ledger_path": "/tmp/x", "memory_ledger": True}).memory_ledger is False


def test_replayed_token_after_restart_refused(tmp_path, monkeypatch):
    monkeypatch.setenv(P.LEDGER_ENV, str(tmp_path / "approvals.db"))
    _evidence, _reg, _tok = _promo()
    from tests.test_crossseed_promotion import _lineage
    ev = _evidence()
    tok = _tok(ev)
    r = _lineage(_reg(), ev)
    r.promotion_policy.memory_ledger = False
    r.promote("m", "v2", evidence=ev, approval=tok)
    assert r.resolve("m")[1] == "v2"
    r2 = _lineage(_reg(), ev)                       # fresh process state: empty used_nonces, same ledger file
    r2.promotion_policy.memory_ledger = False
    with pytest.raises(RegistryError, match="already used"):
        r2.promote("m", "v2", evidence=ev, approval=tok)
    assert r2.resolve("m")[1] == "v1"


def test_two_processes_racing_same_token_exactly_one_wins(tmp_path):
    _evidence, _reg, _tok = _promo()
    ev = _evidence()
    tok = _tok(ev)
    (tmp_path / "ev.json").write_text(json.dumps(ev.to_json()))
    (tmp_path / "tok.json").write_text(json.dumps(asdict(tok)))
    code = """
        import json, os, sys, time
        os.environ["VINCENT_PROMOTION_LEDGER"] = sys.argv[1]
        from vincent.improve import promotion as P
        from vincent.serve.registry import RegistryError
        from tests.test_crossseed_promotion import _lineage, _reg
        d = sys.argv[2]
        ev = P.PromotionEvidence.from_json(json.load(open(d + "/ev.json")))
        tok = P.ApprovalToken(**json.load(open(d + "/tok.json")))
        r = _lineage(_reg(), ev)
        r.promotion_policy.memory_ledger = False
        while not os.path.exists(d + "/go"):
            time.sleep(0.002)
        try:
            r.promote("m", "v2", evidence=ev, approval=tok)
            print("WIN")
        except RegistryError as e:
            print("LOSE", e)
    """
    threading.Timer(2.0, (tmp_path / "go").touch).start()
    outs = _procs(code, 4, str(tmp_path / "approvals.db"), str(tmp_path))
    assert sum(o.startswith("WIN") for o in outs) == 1, outs
    assert all("already used" in o for o in outs if not o.startswith("WIN"))


def test_reused_nonce_with_new_signature_refused(tmp_path):
    led = P.ApprovalLedger(str(tmp_path / "a.db"))
    t1 = P.mint_approval_token("d1", "op", SigningKey.generate("approval"), nonce="n1")
    t2 = P.mint_approval_token("d2", "op", SigningKey.generate("approval"), nonce="n1")
    led.consume(t1)
    with pytest.raises(P.PromotionError, match="already used"):
        led.consume(t2)


def test_many_processes_opening_fresh_ledger_concurrently_never_fail_spuriously(tmp_path):
    """Regression: concurrent first opens raced on PRAGMA journal_mode=WAL ("database is locked"),
    so a racing loser could fail with 'ledger unavailable' instead of 'already used'."""
    code = """
        import os, sys, time
        from vincent.sqlite_wal import connect_wal
        while not os.path.exists(sys.argv[2]):
            time.sleep(0.001)
        db = connect_wal(sys.argv[1], 30)
        db.execute("CREATE TABLE IF NOT EXISTS t (id TEXT PRIMARY KEY)")
        db.execute("BEGIN IMMEDIATE")
        try:
            db.execute("INSERT INTO t VALUES ('x')")
            db.execute("COMMIT")
            print("WIN")
        except Exception as e:
            db.execute("ROLLBACK")
            print("LOSE", type(e).__name__)
    """
    for round_ in range(3):
        go = tmp_path / f"go{round_}"
        threading.Timer(1.5, go.touch).start()
        outs = _procs(code, 10, str(tmp_path / f"fresh{round_}.db"), str(go))
        assert sum(o.startswith("WIN") for o in outs) == 1, outs
        assert all(o.strip() == "LOSE IntegrityError" for o in outs if not o.startswith("WIN")), outs
