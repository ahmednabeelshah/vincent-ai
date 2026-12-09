"""Tests for vincent.quant.research_audit: synthetic positive / negative snippets per check (adversarial cases where
comments, docstrings or prose strings mention the risky pattern), numeric checks with dual verification, and a
real-file check that every committed finding quotes a line that exists verbatim in the pinned Rupaiyya file."""
import json
import textwrap
from fractions import Fraction
from pathlib import Path

import pytest

from vincent.quant import research_audit as ra

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "data" / "rupaiyya_real" / "research_audit_5cf084a.json"


def rules(code, path="x.py", **kw):
    return [(f["rule"], f["line"]) for f in ra.audit_source(path, textwrap.dedent(code).lstrip("\n"), **kw)]


def names(code, **kw):
    return {r for r, _ in rules(code, **kw)}


# ------------------------------------------------------------------------------------------------ look-ahead
def test_shift_negative_feature_flagged():
    assert ("lookahead.future_row_in_feature", 1) in rules('momentum = df["close"].shift(-1) / df["close"] - 1\n')


def test_shift_in_comment_docstring_and_string_ignored():
    code = '''
    """Docstring: never use df.shift(-1) or rows[i+1] or F.lead("close") for features."""
    # momentum = df["close"].shift(-1)
    note = "we avoid shift(-1) and iloc[i+1] here"
    momentum = df["close"].shift(1) / df["close"] - 1
    '''
    assert not {r for r in names(code) if r.startswith("lookahead.future")}


def test_outcome_forward_reads_cleared_not_flagged():
    code = '''
    entry = rows[i+1][1]
    exit_price = rows[i+3][4]
    fwd_ret = df["close"].shift(-12) / df["open"].shift(-1) - 1
    x = bars.select(F.lead("open").over(w).alias("entry"))
    '''
    cleared = []
    found = ra.audit_source("x.py", textwrap.dedent(code), cleared=cleared)
    assert not [f for f in found if f["rule"].startswith("lookahead.future")]
    assert {c["assigned_to"] for c in cleared} == {"entry", "exit_price", "fwd_ret"}


def test_spark_lead_into_feature_flagged():
    code = 'bars = bars.withColumn("vol_spike", F.lead("volume").over(w) / F.col("volume"))\n'
    assert "lookahead.future_row_in_feature" in names(code)


def test_iloc_future_feature_flagged():
    assert "lookahead.future_row_in_feature" in names("signal = df.iloc[i+1]['close'] > level\n")


def test_future_row_in_condition_low():
    code = '''
    for i in range(10):
        if rows[i+1][0] != rows[i][0] + STEP:
            continue
    '''
    found = ra.audit_source("x.py", textwrap.dedent(code))
    assert [(f["rule"], f["severity"]) for f in found] == [("lookahead.future_row_in_condition", "low")]


def test_range_bounds_not_row_reads():
    assert not names("for j in range(i+1, i+4):\n    pass\n")


def test_same_bar_entry_flagged_and_next_open_not():
    assert "lookahead.same_bar_entry" in names('entry_price = df["close"]\n')
    assert "lookahead.same_bar_entry" in names("entry = c\n")
    assert "lookahead.same_bar_entry" not in names('entry_price = df["open"].shift(-1)\n')
    assert "lookahead.same_bar_entry" not in names("entry = rows[i+1][1]\n")
    assert "lookahead.same_bar_entry" in names('t = bars.select(F.col("close").alias("entry"))\n')


def test_window_including_current_bar():
    inc = 'f = bars.withColumn("hi", F.max("high").over(w.rowsBetween(-12, 0)))\n'
    exc = 'f = bars.withColumn("hi", F.max("high").over(w.rowsBetween(-12, -1)))\n'
    assert "lookahead.window_includes_current_bar" in names(inc)
    assert "lookahead.window_includes_current_bar" not in names(exc)
    # comment mentioning rowsBetween(-12, 0) does not trigger
    assert not names("# use rowsBetween(-12, 0) only after close\nx = 1\n")


def test_window_including_current_downgraded_with_next_open_entry():
    code = '''
    window = rows[i-23:i+1]
    entry = rows[i+1][1]
    '''
    sev = {f["rule"]: f["severity"] for f in ra.audit_source("x.py", textwrap.dedent(code))}
    assert sev["lookahead.window_includes_current_bar"] == "info"
    sev = {f["rule"]: f["severity"] for f in ra.audit_source("x.py", "window = rows[i-23:i+1]\n")}
    assert sev["lookahead.window_includes_current_bar"] == "medium"


# ------------------------------------------------------------------------------------------------ leakage
def test_fit_on_full_sample_flagged_train_fit_not():
    assert "leakage.fit_on_unsplit_data" in names("model.fit(X, y)\n")
    assert "leakage.fit_on_unsplit_data" not in names("model.fit(X_train, y_train)\n")
    assert "leakage.fit_on_unsplit_data" not in names("# model.fit(X, y) on full data is forbidden\nz = 1\n")


def test_full_sample_normalisation_flagged_rolling_not():
    assert "leakage.full_sample_statistic" in names('df["z"] = (df["ret"] - df["ret"].mean()) / df["ret"].std()\n')
    assert "leakage.full_sample_statistic" in names('thr = df["ret"].quantile(0.9)\n')
    assert "leakage.full_sample_statistic" not in names('df["z"] = df["ret"].rolling(48).mean()\n')
    assert "leakage.full_sample_statistic" not in names('thr = train["ret"].quantile(0.9)\n')
    assert "leakage.global_scaler" in names("sc = StandardScaler()\n")


# ------------------------------------------------------------------------------------------------ overfitting
GRID_SELECT = '''
GRID = [(z, t) for z in (1.0, 1.5, 2.0) for t in (.56, .60)]
winner = max(GRID, key=score)
'''


def test_uncorrected_grid_flagged():
    found = ra.audit_source("x.py", textwrap.dedent(GRID_SELECT).lstrip())
    g = [f for f in found if f["rule"] == "overfitting.uncorrected_grid"]
    assert len(g) == 1 and g[0]["configs"] == 6 and g[0]["line"] == 1
    assert g[0]["numeric"]["dual_verified"] and g[0]["numeric"]["bonferroni"] == "0.00833333"


def test_corrected_grid_or_no_selection_not_flagged():
    assert "overfitting.uncorrected_grid" not in names(GRID_SELECT + "thr = bonferroni(0.05, len(GRID))\n")
    assert "overfitting.uncorrected_grid" not in names("GRID = [(z, t) for z in (1, 2) for t in (3, 4)]\n")
    # grid only mentioned in a comment
    assert "overfitting.uncorrected_grid" not in names("# GRID = [(z,t) for z in (1,2) for t in (3,4)]\nbest = max(x)\n")


def test_for_loop_grid_nested_product():
    code = '''
    rules = []
    for a in (1, 2):
        for b in (3, 4, 5):
            rules.append((a, b))
    rules.sort()
    '''
    assert ra.parameter_grids(ra.Source("x.py", textwrap.dedent(code))) == [(3, 6, "2 x 3")]


def test_small_trade_minimum():
    assert "overfitting.small_trade_minimum" in names("eligible = [k for k in G if len(rec[k]) >= 30]\n")
    assert "overfitting.small_trade_minimum" not in names('ok = row["trades"] >= 100\n')
    assert "overfitting.small_trade_minimum" not in names('msg = "need len(x) >= 30"\n')


def test_unreachable_market_gate():
    code = '''
    SYMBOLS = ("BTCUSDT", "ETHUSDT")
    ok = row["markets"] >= 10
    '''
    assert "overfitting.unreachable_gate" in names(code)
    assert "overfitting.unreachable_gate" not in names(code.replace(">= 10", ">= 2"))


# ------------------------------------------------------------------------------------------------ survivorship
BT = '''
entry = rows[i+1][1]
exit_price = rows[i+3][4]
net = gross - .0042
'''


def test_hardcoded_universe_long_history_medium():
    code = 'SYMBOLS = ("BTCUSDT", "ETHUSDT")\nSTART_YEAR = 2021\n' + BT
    f = [f for f in ra.audit_source("x.py", code) if f["rule"] == "survivorship.hardcoded_universe"]
    assert f and f[0]["severity"] == "medium" and f[0]["line"] == 1


def test_hardcoded_universe_not_flagged_outside_backtest():
    assert "survivorship.hardcoded_universe" not in names('SYMBOLS = ("BTCUSDT", "ETHUSDT")\n')


def test_current_listing_universe():
    assert "survivorship.current_listing_universe" in names("syms = list(ex.load_markets())\n" + BT)
    assert "survivorship.current_listing_universe" not in names("# ex.load_markets() is not used\n" + BT)


# ------------------------------------------------------------------------------------------------ execution
def test_fill_at_extreme():
    assert "execution.fill_at_bar_extreme" in names("exit_price = h\n")
    assert "execution.fill_at_bar_extreme" in names('fill = bar["low"]\n')
    assert "execution.fill_at_bar_extreme" not in names("exit_price = stop\n")
    assert "execution.fill_at_bar_extreme" not in names("exit_price = o\n")


def test_zero_cost():
    assert "execution.zero_cost" in names("FEE = 0.0\n")
    assert "execution.zero_cost" not in names("FEE = 0.0021\n")
    assert "execution.zero_cost" not in names("# FEE = 0 would be wrong\nx = 1\n")


def test_understated_cost_vs_paper():
    assert "execution.understated_cost" in names(BT.replace(".0042", ".0002"))
    assert "execution.cost_below_round_trip" in names(BT.replace(".0042", ".0010"))
    found = names(BT.replace(".0042", ".0021"))
    assert "execution.understated_cost" not in found and "execution.cost_below_round_trip" not in found


def test_no_funding_on_perp_backtest():
    perp = 'URL = "https://data.binance.vision/data/futures/um/x"\n' + BT
    assert "execution.no_funding" in names(perp)
    assert "execution.no_funding" not in names(perp + "net = net - funding_rate * periods\n")
    # docstring-only mention of perpetuals does not make it a perp backtest
    assert "execution.no_funding" not in names('"""Covers perpetual futures."""\n' + BT)
    # a non-backtest (ingestion) file mentioning perpetual tables is out of scope
    assert "execution.no_funding" not in names('SOURCES = ("rupaiyya_binance_perpetual_5m_stage",)\n')


# ------------------------------------------------------------------------------------------------ OOS
def test_selection_on_oos():
    assert "invalid_oos.selection_on_oos" in names('best = max(configs, key=lambda k: res[k]["oos_pf"])\n')
    assert "invalid_oos.selection_on_oos" not in names('best = max(configs, key=lambda k: res[k]["train_pf"])\n')
    assert "invalid_oos.selection_on_oos" not in names("# best = max(configs, key=oos)\nx = 1\n")


def test_reused_holdout_acknowledgement():
    assert "invalid_oos.reused_holdout" in names('rep = {"limitations": "Historical OOS is not a fresh holdout"}\n')
    assert "invalid_oos.reused_holdout" not in names('# Historical OOS is not a fresh holdout\nx = 1\n')


# ------------------------------------------------------------------------------------------------ numeric
def test_multiple_testing_dual_verified():
    r = ra.multiple_testing(8, Fraction("0.05"))
    assert r == {"m": 8, "alpha": "0.05", "expected_false_positives": "0.4", "bonferroni": "0.00625000",
                 "dual_verified": True, "fwer": "0.3366"}
    big = ra.multiple_testing(402523)
    assert big["expected_false_positives"] == "20126.15" and big["fwer_dual_verified"] is False


def test_holm_and_deflated_sharpe():
    assert ra.holm([0.001, 0.01, 0.04, 0.2], Fraction("0.05"))["rejections"] == 2
    # SR 0.2 over 100 periods: t = 2.0 > 1.645 for one trial, but fails once 144 trials are accounted for
    assert ra.deflated_sharpe("0.2", 100, 1)["verdict"] == "PASS"
    d = ra.deflated_sharpe("0.2", 100, 144)
    assert d["verdict"] == "FAIL" and float(d["critical_z"]) > 3


def test_min_trades_and_degradation_and_split_overlap():
    assert ra.min_trades(0)["verdict"] == "INSUFFICIENT_SAMPLE"
    assert ra.min_trades(150)["verdict"] == "PASS"
    assert ra.oos_is_degradation("0.004", "0.001")["verdict"] == "DEGRADED"
    assert ra.oos_is_degradation("0.004", "0.003")["verdict"] == "HOLDS"
    assert ra.oos_is_degradation("-0.1", "0.2")["verdict"] == "IS_NOT_POSITIVE"
    ok = ra.split_overlap({"is": ["2026-08", "2026-10"], "val": ["2026-10", "2026-11"], "oos": ["2026-11", "2026-12"]})
    assert ok["verdict"] == "PASS"
    bad = ra.split_overlap({"is": [0, 100], "oos": [90, 200]})
    assert bad["verdict"] == "FAIL" and bad["overlapping"] == [["is", "oos"]]


def test_audit_evidence_bundle():
    out = ra.audit_evidence({"configs_tested": 144, "best": {"sharpe": "0.2", "periods": 100}, "trades": 40,
                             "is_metric": "0.01", "oos_metric": "0.002", "pvalues": [0.001, 0.3]})
    assert out["deflated_sharpe"]["verdict"] == "FAIL"
    assert out["min_trades"]["verdict"] == "INSUFFICIENT_SAMPLE"
    assert out["oos_is_degradation"]["verdict"] == "DEGRADED"
    assert out["holm"]["rejections"] == 1


def test_finding_evidence_is_exact_line():
    code = "x = 1\nmomentum = df.shift(-2)\n"
    f = ra.audit_source("x.py", code)[0]
    assert f["line"] == 2 and f["evidence"] == code.splitlines()[1]


# ------------------------------------------------------------------------------------------------ real files
def test_committed_report_shape():
    rep = json.loads(REPORT.read_text())
    assert rep["commit"] == "5cf084a" and rep["findings"]
    for f in rep["findings"]:
        assert set(f) >= {"check", "severity", "file", "line", "evidence", "explanation", "reviewed", "disposition"}
        assert f["severity"] in ra.SEVERITIES and f["reviewed"] is True
        assert f["disposition"] in ("confirmed", "downgraded", "false_positive")
    assert rep["summary"]["unreviewed"] == 0


@pytest.mark.skipif(ra.git_show(ra.AUDITED_FILES[0]) is None, reason="pinned Rupaiyya clone not available")
def test_real_report_quotes_pinned_lines_verbatim():
    rep = json.loads(REPORT.read_text())
    cache = {}
    for f in rep["findings"] + rep["cleared_forward_reads"]:
        if f["file"] not in cache:
            cache[f["file"]] = ra.git_show(f["file"]).splitlines()
            assert ra.git_blob(f["file"]) == rep["files"][f["file"]]["blob"]
        lines = cache[f["file"]]
        assert lines[f["line"] - 1] == f["evidence"], (f["file"], f["line"])
    # regenerating from the pinned blobs reproduces the committed report exactly
    assert ra.run_pinned() == rep


@pytest.mark.skipif(ra.git_show(ra.AUDITED_FILES[0]) is None, reason="pinned Rupaiyya clone not available")
def test_real_report_key_findings():
    rep = ra.run_pinned()
    by = {(f["file"].split("/")[-1], f["line"], f["rule"]): f for f in rep["findings"]}
    assert by[("independent_archive_research.py", 213, "overfitting.unreachable_gate")]["disposition"] == "confirmed"
    assert by[("scalp_5m_calibration.py", 20, "execution.cost_below_round_trip")]["disposition"] == "false_positive"
    assert by[("independent_archive_research.py", 231, "invalid_oos.reused_holdout")]["disposition"] == "false_positive"
    # operational_engine is ingestion only: no findings
    assert not [f for f in rep["findings"] if f["file"] == "research/operational_engine.py"]
    # no unreviewed findings, and every reviewed key matched a real finding
    assert rep["summary"]["unreviewed"] == 0
    assert set(ra.REVIEW_5CF084A) == {(f["file"], f["line"], f["rule"]) for f in rep["findings"]}
