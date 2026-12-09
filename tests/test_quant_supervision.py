"""Vincent's paper-trading supervision layer: read-only, advisory, independently verified (CPU only)."""
from __future__ import annotations

import copy
import itertools
import json
import re
import socket
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from vincent.quant.supervision import anomaly, execution, load_snapshot, load_snapshot_file, supervise
from vincent.quant.supervision.report import _Recs, render_text
from vincent.quant.supervision.snapshot import Plan, user_ref, verify_schema
from vincent.quant.supervision.synthetic import build, iso
from vincent.quant.supervision.verify import Figure
from vincent.quant.tasks import risk, rupaiyya_ref

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "vincent" / "quant" / "supervision"
needs_clone = pytest.mark.skipif(not rupaiyya_ref.available(), reason="pinned Rupaiyya clone not available")


@pytest.fixture(scope="module")
def demo():
    return build()


@pytest.fixture(scope="module")
def report(demo):
    return supervise(demo)


def _ids(rep):
    return {r["id"] for r in rep["recommendations"]}


# ------------------------------------------------------------------------------------------- advisory boundary
def test_report_is_advisory_only_and_json(report):
    assert report["boundary"] == "advisory_only"
    assert report["automated_actions"] == []
    assert not any(report["capabilities"].values())
    for r in report["recommendations"]:
        assert r["automated_action"] is None and r["owner"].startswith("human")
        assert set(r) == {"id", "severity", "category", "finding", "suggested_review", "evidence", "refs", "owner",
                          "automated_action", "status"}
    json.dumps(report)   # fully serialisable


def test_recommendations_never_contain_orders_or_parameter_changes(report):
    text = json.dumps(report["recommendations"]).lower()
    for word in ("place order", "buy ", "sell ", "set sl", "set tp", "tbr_long_min", "vol_z_min", "sl_pct", "leverage"):
        assert word not in text


def test_package_has_no_write_or_network_paths():
    banned = re.compile(r"^\s*(import|from)\s+(requests|urllib|http|socket|aiohttp|httpx|supabase|subprocess)\b", re.M)
    for f in PKG.glob("*.py"):
        src = f.read_text()
        assert not banned.search(src), f
        assert not re.search(r"open\([^)]*['\"][wax+]", src), f
        assert "write_text" not in src and "write_bytes" not in src, f
        assert "rupaiyya_record_paper_event" not in src and "rupaiyya_paper_decide" not in src, f


def test_runs_with_network_disabled(monkeypatch, demo):
    def deny(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket, "create_connection", deny)
    monkeypatch.setattr(socket, "getaddrinfo", deny)
    rep = supervise(demo, check_pins=False)
    assert rep["verification"]["disagree"] == []


def test_input_never_mutated(demo):
    before = copy.deepcopy(demo)
    snap = load_snapshot(demo)
    supervise(snap, check_pins=False)
    assert demo == before
    with pytest.raises(TypeError):
        snap.plans["x"] = None


def test_user_ids_are_pseudonymised(demo, report):
    text = json.dumps(report)
    assert "demo-user" not in text
    assert user_ref("demo-user-0") in text
    assert user_ref("a") != user_ref("b") and user_ref("a") == user_ref("a")


# ------------------------------------------------------------------------------------------- verification
def test_all_figures_independently_verified(report):
    v = report["verification"]
    assert v["figures"] > 200 and v["agree"] == v["figures"] and v["disagree"] == []
    assert all(r["status"] == "verified" for r in report["recommendations"])
    for ident in report["attribution"]["identities"]:
        assert ident["value"] == "0" and ident["agree"]


def test_disagreeing_figure_withholds_recommendation_and_raises_mismatch(monkeypatch, demo):
    monkeypatch.setattr(risk.RiskSharpe, "alt", lambda self, p: 999.0)
    rep = supervise(demo, check_pins=False)
    assert "portfolio.sharpe_per_trade" in rep["verification"]["disagree"]
    mm = [r for r in rep["recommendations"] if r["id"] == "VERIFICATION-MISMATCH"]
    assert mm and mm[0]["severity"] == "critical" and mm[0]["status"] == "withheld_unverified"


def test_recs_status_follows_evidence():
    good = Figure("a", "1", "1", "", "m", "1", "1", True)
    bad = Figure("b", "1", "1", "", "m", "1", "2", False)
    r = _Recs({"a": good, "b": bad})
    r.add("X", "low", "c", "f", "r", ["a"])
    r.add("Y", "low", "c", "f", "r", ["a", "b"])
    assert [i["status"] for i in r.items] == ["verified", "withheld_unverified"]
    assert r.fig("b") is None and r.fig("a") == 1


def test_returns_three_ways_match_simulator_floats(demo):
    snap = load_snapshot(demo)
    ex = execution.analyze(snap)
    closed = [r for r in ex["positions"] if "recorded" in r]
    assert len(closed) == 40
    for r in closed:
        assert not r["issues"]
        assert abs(r["realized_r"] - r["recorded"]["realized_r"]) <= execution.RECORD_TOL
        for f in r["figures"]:
            assert f.agree, f


@needs_clone
def test_schema_pins_found_in_pinned_rupaiyya():
    out = verify_schema()
    assert out["all_found"], [k for k, v in out["rules"].items() if not v["found"]]


@needs_clone
def test_pinned_replay_matches_recorded(demo):
    rep = supervise(demo, cross_check=True)
    x = rep["rupaiyya"]["pinned_replay"]
    assert x["available"] and x["cases"] == 40 and x["mismatches"] == []


@needs_clone
def test_exit_event_matches_pinned_code():
    plans = [{"side": "LONG", "entry": 100.0, "sl": 99.4, "tp1": 100.6, "tp2": 101.2},
             {"side": "SHORT", "entry": 2.1, "sl": 2.1126, "tp1": 2.0874, "tp2": 2.0748}]
    cases, mine = [], []
    for pj in plans:
        plan = Plan("s", "X", 1 if pj["side"] == "LONG" else -1, *(Fraction(repr(pj[k])) for k in ("entry", "sl", "tp1", "tp2")),
                    "", "", 0, 1)
        lo, hi = min(pj["tp2"], pj["sl"]), max(pj["tp2"], pj["sl"])
        for i, has in itertools.product(range(-3, 44), (False, True)):
            px = round(lo + (hi - lo) * i / 40, 6)
            cases.append({"kind": "exit_event", "plan": pj, "price": px, "has_tp1": has})
            mine.append(execution.exit_event(plan, Fraction(repr(px)), has))
    got = rupaiyya_ref.cross_check(cases)
    assert [g["event"] for g in got] == mine


# ------------------------------------------------------------------------------------------- tamper detection
def _tamper(demo, fn):
    d = copy.deepcopy(demo)
    fn(d)
    return supervise(d, check_pins=False)


def test_tampered_stored_return_is_critical_and_excluded(demo):
    def f(d):
        d["outcomes"][0]["realized_r"] = d["outcomes"][0]["realized_r"] + 0.01
    rep = _tamper(demo, f)
    assert "EXECUTION-RECORDED-RETURNS" in _ids(rep)
    assert any(r["severity"] == "critical" for r in rep["recommendations"])
    assert len(rep["attribution"]["excluded"]) == 1


@pytest.mark.parametrize("mutate,code", [
    (lambda d: d["events"].remove(next(e for e in d["events"] if e["event_key"] == "entry")), "state_events_mismatch"),
    (lambda d: next(e for e in d["events"] if e["event_key"] == "entry")["details"].update(fill_assumption="MID"), "fill_assumption"),
    (lambda d: next(e for e in d["events"] if e["event_key"] == "entry")["details"].update(venues=["A", "A", "B"]), "entry_venues"),
    (lambda d: next(e for e in d["events"] if e["event_key"] == "tp1")["details"].update(fraction_closed=0.4), "tp1_fraction"),
    (lambda d: next(e for e in d["events"] if e["event_key"] == "sl")["details"].update(exit_cost_rate=0.001), "cost_rates"),
    (lambda d: d["outcomes"][0].update(close_reason="tp2" if d["outcomes"][0]["close_reason"] != "tp2" else "sl"), "outcome_reason"),
])
def test_lifecycle_tampering_detected(demo, mutate, code):
    d = copy.deepcopy(demo)
    mutate(d)
    ex = execution.analyze(load_snapshot(d))
    assert code in {i.code for i in ex["issues"]}


def test_malformed_details_do_not_abort_audit(demo):
    d = copy.deepcopy(demo)
    next(e for e in d["events"] if e["event_key"] == "sl")["details"]["exit_cost_rate"] = ["bad"]
    next(e for e in d["events"] if e["event_key"] == "tp2")["details"]["price"] = {"x": 1}
    rep = supervise(d, check_pins=False)
    codes = {i["code"] for i in rep["issues"]}
    assert {"cost_rates", "exit_price_invalid"} <= codes and rep["verification"]["disagree"] == []


def test_exit_price_inconsistent_with_event(demo):
    d = copy.deepcopy(demo)
    sl = next(e for e in d["events"] if e["event_key"] == "sl")
    plan = next(p for p in d["plans"] if p["signal_id"] == sl["signal_id"])
    sl["details"]["price"] = plan["entry"]          # an "sl" exit at the entry price is impossible
    codes = {i.code for i in execution.analyze(load_snapshot(d))["issues"]}
    assert "exit_event_inconsistent" in codes


def test_invalid_and_duplicate_rows_reported(demo):
    d = copy.deepcopy(demo)
    p = d["plans"][0]
    p["sl"], p["tp2"] = p["tp2"], p["sl"]           # breaks the level order check
    d["outcomes"].append(dict(d["outcomes"][1], realized_r=5.0))   # conflicting duplicate
    snap = load_snapshot(d)
    codes = {i.code for i in snap.issues}
    assert {"invalid_row", "duplicate_row", "orphan_position"} <= codes
    assert d["plans"][0]["signal_id"] not in snap.plans
    assert (d["outcomes"][1]["signal_id"], user_ref(d["outcomes"][1]["firebase_uid"])) not in snap.outcomes
    assert "INTEGRITY-SNAPSHOT" in _ids(supervise(snap, check_pins=False))


def test_non_reference_quotes_ignored(demo):
    d = copy.deepcopy(demo)
    d["quotes"]["mode"] = "LIVE"
    snap = load_snapshot(d)
    assert not snap.quotes and "quotes_not_reference_only" in {i.code for i in snap.issues}


def test_snapshot_file_exact_decimals_and_nan_rejected(tmp_path, demo):
    f = tmp_path / "s.json"
    f.write_text(json.dumps(demo))
    snap = load_snapshot_file(str(f))
    p = next(iter(snap.plans.values()))
    assert p.entry == Fraction(repr(next(x for x in demo["plans"] if x["signal_id"] == p.signal_id)["entry"]))
    f.write_text('{"as_of": 1, "plans": [], "returns_history": {"X": [NaN]}}')
    with pytest.raises(ValueError):
        load_snapshot_file(str(f))


# ------------------------------------------------------------------------------------------- exposure
def test_exposure_figures(report):
    figs = {f["name"]: f for f in report["portfolio_risk"]["figures"]}
    assert figs["open_positions"]["value"] == "6" and figs["armed_positions"]["value"] == "2"
    longs = 4  # i % 3 != 0 for i in 0..5
    assert figs["net_units"]["value"] == str(longs - (6 - longs))
    assert Fraction(figs["symbol_hhi"]["value"]) == sum(Fraction(n, 6) ** 2 for n in (2, 2, 1, 1))
    assert report["portfolio_risk"]["clusters"][0]["symbols"] == ["BTCUSDT", "ETHUSDT"]
    assert "MONITORING-BLIND-POSITIONS" in _ids(report)
    assert len(report["portfolio_risk"]["blind"]) == 2


def test_slot_cap_usage_and_violation():
    d = build(n_closed=0, n_open=0, n_armed=31, n_expired=0, users=1)
    rep = supervise(d, check_pins=False)
    assert "EXPOSURE-SLOT-CAP-EXCEEDED" in _ids(rep)
    d = build(n_closed=0, n_open=0, n_armed=25, n_expired=0, users=1)
    rep = supervise(d, check_pins=False)
    assert "EXPOSURE-SLOT-USAGE" in _ids(rep) and "EXPOSURE-SLOT-CAP-EXCEEDED" not in _ids(rep)


def test_risk_to_stop_uses_simulator_semantics(demo):
    rep = supervise(demo, check_pins=False)
    tot = Fraction(next(f for f in rep["portfolio_risk"]["figures"] if f["name"] == "total_risk_to_stop_r")["value"])
    snap = load_snapshot(demo)
    want = Fraction(0)
    for k, pos in snap.positions.items():
        if pos.state in ("armed", "open"):
            plan = snap.plans[k[0]]
            fill = Fraction(repr(snap.events[k]["entry"].details["price"])) if pos.state == "open" else plan.entry
            want -= execution.returns_exact(plan, fill, plan.sl)[0]
    assert tot == want and 8 * Fraction(13, 10) < tot < 8 * Fraction(14, 10)   # 1R + 21 bps costs / 60 bps stop each


def test_pending_exit_and_overdue(demo):
    d = copy.deepcopy(demo)
    as_of = load_snapshot(d).as_of_ms
    opened = next(p for p in d["positions"] if p["state"] == "open")
    plan = next(p for p in d["plans"] if p["signal_id"] == opened["signal_id"])
    q = next(q for q in d["quotes"]["prices"] if q["symbol"] == plan["symbol"])
    q["price"] = plan["sl"] * (0.99 if plan["side"] == "LONG" else 1.01)     # fresh mark already through the stop
    q["received_at"] = as_of - 1000
    rep = supervise(d, check_pins=False)
    assert any(p["event"] == "sl" for p in rep["portfolio_risk"]["pending_exit"])
    assert "MONITORING-OVERDUE" not in _ids(rep)
    d["as_of"] = iso(as_of + 2 * 3_600_000)                                   # every live plan now past expiry
    rep = supervise(d, check_pins=False)
    assert "MONITORING-OVERDUE" in _ids(rep)


# ------------------------------------------------------------------------------------------- attribution
def test_attribution_reuses_risk_variants(report):
    figs = {f["name"]: f for f in report["attribution"]["figures"]}
    for name, variant in (("portfolio.sharpe_per_trade", "risk.sharpe"), ("portfolio.max_drawdown_pct", "risk.max_drawdown"),
                          ("portfolio.var95_pct", "risk.var_hist"), ("portfolio.es95_pct", "risk.es_hist"),
                          ("portfolio.profit_factor", "risk.profit_factor"), ("portfolio.win_rate_pct", "risk.win_rate")):
        assert figs[name]["method"].startswith(variant), (name, figs[name]["method"])
        assert figs[name]["agree"]
    groups = report["attribution"]["groups"]
    assert set(groups) == {"symbol", "side", "source_mode", "close_reason", "tp1_hit"}
    total = Fraction(figs["portfolio.total_r"]["value"])
    for dim, g in groups.items():
        assert sum(Fraction(next(f for f in figs_ if f["name"].endswith(".total_r"))["value"]) for figs_ in g.values()) == total


def test_attribution_expectancy_matches_recorded_mean(demo, report):
    figs = {f["name"]: f for f in report["attribution"]["figures"]}
    rs = [Fraction(repr(o["realized_r"])) for o in demo["outcomes"]]
    assert Fraction(figs["portfolio.expectancy_r"]["value"]) == sum(rs) / len(rs)


def test_small_sample_marked_descriptive():
    rep = supervise(build(n_closed=8), check_pins=False)
    assert "PERFORMANCE-INSUFFICIENT-SAMPLE" in _ids(rep)
    assert "PERFORMANCE-NEGATIVE-EXPECTANCY" not in _ids(rep)


# ------------------------------------------------------------------------------------------- anomalies
def test_run_probability_dp_matches_enumeration():
    for n, L, p in ((6, 2, Fraction(1, 3)), (8, 3, Fraction(1, 2)), (7, 1, Fraction(2, 5))):
        brute = Fraction(0)
        for seq in itertools.product((0, 1), repeat=n):
            if anomaly.longest_run([bool(x) for x in seq]) >= L:
                k = sum(seq)
                brute += p ** k * (1 - p) ** (n - k)
        assert anomaly.p_run_at_least(n, L, p) == brute
        assert abs(anomaly.p_run_recurrence(n, L, float(p)) - float(brute)) < 1e-12


def test_drift_and_streak_flagged():
    rs = [Fraction(1)] * 12 + [Fraction(-1)] * 8 + [Fraction(1), Fraction(-1)] * 5 + [Fraction(-1)] * 10
    d = anomaly.drift(rs)
    assert d["flag"] and d["figure"].agree
    s = anomaly.streak(rs)
    assert s["longest"] == 11 and s["flag"] and all(f.agree for f in s["figures"])


def test_robust_outlier_flagged():
    items = [{"ref": str(i), "x": Fraction(i % 3)} for i in range(20)] + [{"ref": "big", "x": Fraction(50)}]
    out = anomaly.robust_outliers("o", items, "bps")
    assert [f["ref"] for f in out["flags"]] == ["big"] and all(f.agree for f in out["figures"])


def test_signal_consistency(demo):
    d = copy.deepcopy(demo)
    s0 = next(s for s in d["signals"] if s["side"] == "LONG")
    s0["tbr"] = 0.5
    s1 = d["signals"][1]
    next(p for p in d["plans"] if p["signal_id"] == s1["signal_id"])["entry"] = s1["entry"] * 1.01
    issues = anomaly.signal_consistency(load_snapshot(d))
    codes = {(i.code, i.ref) for i in issues}
    assert ("signal_side_vs_tbr", s0["signal_id"]) in codes
    assert not anomaly.signal_consistency(load_snapshot(demo))


# ------------------------------------------------------------------------------------------- CLI
def test_cli_demo_text_and_json(tmp_path, demo):
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "supervise_rupaiyya.py"), "--demo", "--text"],
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0 and "advisory only" in out.stdout
    f = tmp_path / "snap.json"
    f.write_text(json.dumps(demo))
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "supervise_rupaiyya.py"), str(f)],
                         capture_output=True, text=True, timeout=120)
    rep = json.loads(out.stdout)
    assert rep["boundary"] == "advisory_only" and rep["snapshot"]["sha256"]
    assert "advisory only" in render_text(rep)
