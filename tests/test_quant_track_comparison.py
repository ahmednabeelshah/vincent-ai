"""Historical / shadow / paper comparison: uncertainty, pseudo-replication, claim policy and the real-data result."""
from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from vincent.quant.supervision import comparison as C

# statistics come from the research-integrity engine (merged separately); skip cleanly until it is present
pytest.importorskip("vincent.quant.research_integrity.stats")

ROOT = Path(__file__).resolve().parents[1]


def _iid(n, mu, sd, seed):
    r = random.Random(seed)
    return [r.gauss(mu, sd) for _ in range(n)]


def test_known_means_are_recovered_with_honest_intervals():
    t = C.Track("x", "paper", values=_iid(400, 0.001, 0.01, 1))
    s = C.summarize(t)
    assert s["ci"][0] < 0.001 < s["ci"][1]
    assert s["n_eff"] <= 400 and s["basis"] == "per_trade"
    assert s["ci_bootstrap"][0] < s["mean"] < s["ci_bootstrap"][1]


def test_pseudo_replication_shrinks_effective_sample_and_widens_interval():
    base = _iid(60, 0.0, 0.01, 2)
    noise = _iid(300, 0, 0.0005, 3)
    # 5 venues echo one decision; ordered venue-major so the echoes are NOT adjacent in time order and
    # autocorrelation alone cannot see them -- only the cluster structure can
    repl = [base[i] + noise[j * 60 + i] for j in range(5) for i in range(60)]
    clusters = [i for _ in range(5) for i in range(60)]
    naive = C.summarize(C.Track("naive", "shadow", values=repl))
    clustered = C.summarize(C.Track("clustered", "shadow", values=repl, clusters=clusters))
    assert clustered["n_eff"] < 80 < naive["n_eff"]
    assert clustered["se_hac"] > naive["se_hac"] * 1.5


def test_claim_policy_never_lets_shadow_or_small_samples_support_profit():
    strong = _iid(300, 0.01, 0.01, 4)
    rep = C.run([C.Track("sh", "shadow", values=strong), C.Track("pp", "paper", values=_iid(20, 0.01, 0.01, 5))])
    assert rep["tracks"]["sh"]["verdict"] == "POSITIVE_EDGE_SUPPORTED"
    assert rep["tracks"]["pp"]["verdict"] == "INSUFFICIENT_SAMPLE"
    assert rep["profitability_supported_by"] == []          # shadow alone never counts; paper too small
    rep = C.run([C.Track("pp", "paper", values=strong)])
    assert rep["profitability_supported_by"] == ["pp"]


def test_aggregate_only_history_is_untestable_not_assumed():
    h = C.Track("hist", "historical", summary={"n": 2417, "mean": 0.002, "pf": 1.4})
    p = C.Track("pp", "paper", values=_iid(100, -0.001, 0.01, 6))
    rep = C.run([h, p])
    assert rep["tracks"]["hist"]["verdict"] == "UNTESTABLE"
    comp = rep["comparisons"][0]
    assert comp["status"] == "UNTESTABLE" and "aggregate-only" in comp["reason"]


def test_explanations_only_use_supplied_evidence():
    a = C.summarize(C.Track("a", "shadow", values=_iid(200, 0.0, 0.01, 7)))
    b = C.summarize(C.Track("b", "paper", values=_iid(200, -0.004, 0.01, 8)))
    c = C.compare(a, b)
    assert C.explain(c, {}) == [{"driver": "unexplained", "evidence": "no driver evidence supplied"}] or \
        C.explain(c, {})[0]["driver"] == "sampling_noise"
    ex = C.explain(c, {"cost_round_trip": {"from": 0.0010, "to": 0.0031},
                       "out_of_plan": {"share": 0.5, "mean_outside": -0.4, "mean_inside": -0.2}})
    drivers = {e["driver"] for e in ex}
    assert {"cost_model_difference", "out_of_plan_fills"} <= drivers
    cost = next(e for e in ex if e["driver"] == "cost_model_difference")
    assert cost["magnitude"] == pytest.approx(-0.0021)


def test_drift_detects_deterioration_and_paired_beats_unpaired():
    vals = _iid(150, 0.004, 0.005, 9) + _iid(150, -0.004, 0.005, 10)
    d = C.drift(C.Track("t", "paper", values=vals))
    assert d["deteriorating"] is True
    sh = _iid(80, 0.0, 0.02, 11)
    pp = [v - 0.003 + e for v, e in zip(sh, _iid(80, 0, 0.002, 12))]   # same decisions, execution costs 30 bps
    pr = C.paired("p", sh, pp)
    unp = C.compare(C.summarize(C.Track("s", "shadow", values=sh)), C.summarize(C.Track("q", "paper", values=pp)))
    assert pr["status"] == "DIFFERENT" and unp["status"] == "NOT_DISTINGUISHABLE"


def test_adversarial_inputs_rejected(tmp_path):
    with pytest.raises(ValueError):
        C.Track("bad", "backtest", values=[0.1, 0.2, 0.3])
    with pytest.raises(ValueError):
        C.Track("nan", "paper", values=[0.1, float("nan"), 0.2])
    with pytest.raises(ValueError):
        C.Track("len", "paper", values=[0.1, 0.2, 0.3], clusters=[1, 2])
    with pytest.raises(ValueError):
        C.Track("empty", "paper")
    with pytest.raises(ValueError):
        C.paired("p", [0.1, 0.2], [0.1])
    rep = C.run([C.Track("pp", "paper", values=_iid(50, 0, 0.01, 13))], as_of="t0")
    h = tmp_path / "hist.jsonl"
    C.append_history(str(h), rep)
    C.append_history(str(h), rep)
    rows = [json.loads(x) for x in h.read_text().splitlines()]
    assert len(rows) == 2 and rows[0]["tracks"]["pp"]["n"] == 50


def test_real_rupaiyya_composite_family():
    import importlib.util
    spec = importlib.util.spec_from_file_location("ctr", ROOT / "scripts" / "compare_tracks_real.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rep = mod.build()
    sh, pp = rep["tracks"]["composite_shadow_h1"], rep["tracks"]["paper_ledger"]
    assert sh["n"] == 2235 and pp["n"] == 232
    assert sh["n_eff"] < 300                         # bar clustering: thousands of rows, ~a hundred independent
    assert sh["verdict"] == pp["verdict"] == "NEGATIVE_EDGE"
    assert pp["mean"] == pytest.approx(-0.001844, abs=5e-6)
    p = rep["paired"][0]
    assert p["n"] == 52 and p["status"] == "DIFFERENT" and p["mean"] < 0
    assert rep["profitability_supported_by"] == []
    assert rep["historical_stage"].startswith("ABSENT")
    stored = json.loads((ROOT / "data" / "rupaiyya_real" / "track_comparison_20261209.json").read_text())
    assert stored["tracks"]["paper_ledger"]["n"] == 232 and stored["paired"][0]["n"] == 52


def test_degenerate_series_are_untestable_not_crashes():
    s = C.summarize(C.Track("flat", "paper", values=[0.001] * 50))
    assert C.verdict(s) == "UNTESTABLE" and "ZERO_VARIANCE" in s["notes"]
    one = C.summarize(C.Track("one", "paper", values=[0.01, 0.02, 0.03, 0.04], clusters=[1, 1, 1, 1]))
    assert one["n_eff"] == 1.0 and C.verdict(one) == "UNTESTABLE"
    distinct = C.summarize(C.Track("d", "paper", values=[0.01, -0.02, 0.03, 0.04, 0.0], clusters=[1, 2, 3, 4, 5]))
    assert distinct["ci"] is not None and "clusters" not in distinct["n_eff_by"]
    # a fabricated perfect record never supports a claim
    assert C.run([C.Track("fake", "paper", values=[0.002] * 500)])["profitability_supported_by"] == []
