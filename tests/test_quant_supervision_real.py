"""Supervision against the real, anonymised Rupaiyya Supabase export of 2026-12-09 (read-only, md5-pinned).

Confirmed defects in Rupaiyya's paper simulator (pinned c896a58 code, reproduced on live data) are pinned here so
Vincent keeps detecting them: fills accepted at/through the stop or TP1, and exit labels whose sign contradicts P&L.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest
from fractions import Fraction

from vincent.quant.supervision import supervise
from vincent.quant.supervision.ingest import (EXPORT_SQL_V1, FIELDS_V1, ExportError, incremental, load_export,
                                              load_export_file, parse_lines, verify_manifest)
from vincent.quant.tasks import rupaiyya_ref

ROOT = Path(__file__).resolve().parents[1]
BLOB = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.txt"
MANIFEST = ROOT / "data" / "rupaiyya_real" / "paper_export_20261209.manifest.json"


@pytest.fixture(scope="module")
def snap():
    return load_export_file(str(BLOB), str(MANIFEST))


@pytest.fixture(scope="module")
def report(snap):
    return supervise(snap)


def test_export_integrity_and_anonymity():
    blob = BLOB.read_text()
    m = json.loads(MANIFEST.read_text())
    assert hashlib.md5(blob.encode()).hexdigest() == m["md5"] == "9e3e07260727ba9f9f2262a2d4b058f3"
    rows = parse_lines(blob)
    assert len(rows) == m["n"] == 296
    assert all(len(r["user"]) == 12 and int(r["user"], 16) >= 0 for r in rows)   # in-database hash only
    assert "firebase_uid" in EXPORT_SQL_V1 and "sha256" in EXPORT_SQL_V1 and EXPORT_SQL_V1.lstrip().startswith("with")
    for word in ("insert", "update", "delete", "drop", "alter", "grant", "truncate"):
        assert f" {word} " not in f" {EXPORT_SQL_V1.lower()} "


def test_manifest_tamper_and_schema_rejected():
    blob = BLOB.read_text()
    m = json.loads(MANIFEST.read_text())
    with pytest.raises(ExportError):
        verify_manifest(blob.replace("|sl|", "|tp2|", 1), m["n"], m["md5"])
    with pytest.raises(ExportError):
        verify_manifest(blob, m["n"] + 1, m["md5"])
    first = blob.split("\n")[0]
    with pytest.raises(ExportError):
        parse_lines(first + "|extra")
    with pytest.raises(ExportError):
        parse_lines(first + "\n" + first)                     # duplicate position
    assert len(FIELDS_V1) == 33


def test_incremental_detects_rewritten_terminal_rows():
    blob = BLOB.read_text()
    lines = blob.split("\n")
    assert incremental(blob, blob) == {"added": [], "removed": [], "changed": [], "terminal_rewritten": []}
    edited = lines[0].rsplit("|", 1)[0] + "|0.5"              # a closed outcome's net % rewritten
    diff = incremental(blob, "\n".join([edited] + lines[1:]))
    assert len(diff["terminal_rewritten"]) == 1
    diff = incremental("\n".join(lines[1:]), blob)
    assert len(diff["added"]) == 1


def test_real_data_fully_verified(report):
    v = report["verification"]
    assert v["disagree"] == [] and v["agree"] == v["figures"] > 1000
    ex = {f["name"]: f for f in report["execution_quality"]["figures"]}
    assert ex["recorded_return_consistency_pct"]["value"] == "100"     # all 232 stored outcomes reproduced
    assert report["execution_quality"]["counts"] == {"positions": 296, "entered": 232, "expired_unfilled": 64,
                                                     "closed_verified": 232}


def test_real_data_portfolio_metrics(report):
    f = {x["name"]: x for x in report["attribution"]["figures"]}
    assert f["portfolio.trades"]["value"] == "232"
    assert f["portfolio.total_r"]["display"] == "-71.3168"
    assert f["portfolio.win_rate_pct"]["display"] == "33.19"
    assert f["portfolio.profit_factor"]["display"] == "0.498"
    assert f["portfolio.mean_r_t_stat"]["display"] == "-3.864"
    ids = {r["id"]: r for r in report["recommendations"]}
    assert ids["PERFORMANCE-NEGATIVE-EXPECTANCY"]["severity"] == "high"


def test_confirmed_defect_fills_outside_plan(report):
    codes = [i["code"] for i in report["issues"]]
    assert codes.count("entry_beyond_stop") == 64
    assert codes.count("entry_beyond_tp1") == 47
    assert codes.count("exit_label_sign_mismatch") == 24
    ids = {r["id"] for r in report["recommendations"]}
    assert {"EXECUTION-FILL-OUTSIDE-PLAN", "EXECUTION-EXIT-LABELS"} <= ids
    f = {x["name"]: x for x in report["execution_quality"]["figures"]}
    # Root cause evidence: out-of-plan fills follow much later approvals; inside-plan trades still lose.
    assert Fraction(f["median_approval_delay_min_outside_plan"]["value"]) > 2 * Fraction(f["median_approval_delay_min_inside_plan"]["value"])
    assert Fraction(f["expectancy_r_fills_inside_plan"]["value"]) < 0
    assert Fraction(f["expectancy_r_fills_outside_plan"]["value"]) < Fraction(f["expectancy_r_fills_inside_plan"]["value"])


def test_fill_outside_plan_detected_on_minimal_case(snap):
    d = copy.deepcopy(snap)
    first = next(p for p in d["positions"] if p["state"] == "closed")
    plan = next(p for p in d["plans"] if p["signal_id"] == first["signal_id"])
    for e in d["events"]:
        if e["signal_id"] == plan["signal_id"] and e["event_key"] == "entry":
            e["details"]["price"] = plan["entry"]          # a fill exactly at plan entry is not flagged
    codes = {(i["code"], i["ref"].split("/")[0]) for i in supervise(d, check_pins=False)["issues"]}
    assert ("entry_beyond_stop", plan["signal_id"]) not in codes


@pytest.mark.skipif(not rupaiyya_ref.available(), reason="pinned Rupaiyya clone not available")
def test_real_outcomes_match_pinned_simulator(snap):
    rep = supervise(snap, cross_check=True)
    x = rep["rupaiyya"]["pinned_replay"]
    assert x["cases"] == 232 and x["mismatches"] == []


def test_load_export_requires_manifest_match():
    blob = BLOB.read_text()
    with pytest.raises(ExportError):
        load_export(blob, 296, "0" * 32, 0, "x")


def test_field_injection_rejected():
    first = BLOB.read_text().split("\n")[0]
    sid = first.split("|", 1)[0]
    with pytest.raises(ExportError):
        parse_lines(first.replace(sid, sid + "|LONG", 1))      # a '|' inside a value shifts every field
