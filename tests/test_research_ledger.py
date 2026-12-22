import json
import sys
import tempfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vincent.research_ledger import ledger, propose, rank  # noqa: E402

SEED = ROOT / "research" / "ledger"


def rec(i, scope="standin", mech="m", bn="b", verdict="SUPPORTED", **kw):
    r = {"id": i, "scope": scope, "mechanism": mech, "bottleneck": bn, "verdict": verdict, "source": "t"}
    if verdict == "SUPPORTED" and "gain" not in kw:
        kw["gain"] = 0.05
    r.update(kw)
    return r


def fresh(tmp_path, recs):
    p = tmp_path / "l.jsonl"
    for r in recs:
        ledger.append(p, r)
    return p


def test_chain_detects_edit_delete_reorder(tmp_path):
    p = fresh(tmp_path, [rec("a"), rec("b", mech="n"), rec("c", mech="o")])
    assert len(ledger.load(p)) == 3
    lines = p.read_text().splitlines()
    p.write_text("\n".join([lines[0], lines[2], lines[1]]) + "\n")
    with pytest.raises(ValueError):
        ledger.load(p)
    p.write_text("\n".join(lines[:1] + lines[2:]) + "\n")
    with pytest.raises(ValueError):
        ledger.load(p)
    p.write_text("\n".join(lines).replace('"gain":0.05', '"gain":0.5', 1) + "\n")
    with pytest.raises(ValueError):
        ledger.load(p)


def test_validation_and_duplicates(tmp_path):
    p = tmp_path / "l.jsonl"
    with pytest.raises(ValueError):
        ledger.append(p, rec("x", scope="bogus"))
    with pytest.raises(ValueError):
        ledger.append(p, rec("x", verdict="MAYBE"))
    with pytest.raises(ValueError):
        ledger.append(p, rec("x", verdict="SUPPORTED", gain=float("nan")))
    with pytest.raises(ValueError):
        ledger.append(p, {"id": "x", "scope": "native", "mechanism": "m", "bottleneck": "b", "verdict": "SUPPORTED", "source": "t"})
    ledger.append(p, rec("x"))
    with pytest.raises(ValueError):
        ledger.append(p, rec("x"))


def test_never_repeat_rules(tmp_path):
    p = fresh(tmp_path, [rec("1", mech="a", verdict="NOT_SUPPORTED"), rec("2", mech="a", verdict="NOT_SUPPORTED"),
                         rec("3", mech="b", verdict="NOT_SUPPORTED"), rec("4", mech="b", verdict="SUPPORTED"),
                         rec("5", mech="c", verdict="NOT_SUPPORTED", never_repeat=True),
                         rec("6", scope="native", mech="d", verdict="NOT_SUPPORTED")])
    banned = rank.never_repeat(ledger.load(p))
    assert banned == ["a", "c"]


def test_standin_never_counts_as_native_support(tmp_path):
    chain = ledger.load(fresh(tmp_path, [rec("1", mech="a", gain=0.1)]))
    cat = {"a": {"family": "f", "targets": ["b"], "est_cost_s": 3600}}
    out = rank.priorities(chain, cat)
    assert out[0]["needs_native_confirmation"] is True and out[0]["native_records"] == 0
    assert out[0]["expected_gain"] == round(0.5 * 0.1 / (0.5 + 2.0), 4)


def test_pending_native_blocks_duplicate_and_parts(tmp_path):
    chain = ledger.load(fresh(tmp_path, [rec("1", scope="native", mech="whole", verdict="PENDING")]))
    cat = {"whole": {"family": "f", "targets": ["b"], "est_cost_s": 10},
           "part": {"family": "f", "targets": ["b"], "est_cost_s": 10, "part_of": "whole"},
           "other": {"family": "g", "targets": ["b"], "est_cost_s": 10}}
    names = [c["mechanism"] for c in rank.priorities(chain, cat)]
    assert names == ["other"]


def test_headroom_unmeasured_first_and_chance_scaling(tmp_path):
    chain = ledger.load(fresh(tmp_path, [rec("1", scope="native", mech="m", bn="acc", verdict="INCONCLUSIVE", value=0.25, chance=0.25),
                                         rec("2", scope="native", mech="n", bn="tok", verdict="INCONCLUSIVE", value=0.9, chance=0.0),
                                         rec("3", mech="o", bn="unmeasured", verdict="NOT_SUPPORTED")]))
    rows = rank.bottlenecks(chain)
    assert [r["bottleneck"] for r in rows] == ["unmeasured", "acc", "tok"]
    assert rows[1]["headroom"] == 1.0 and rows[2]["headroom"] == 0.1


def test_stagnation_needs_enough_data_and_resets_on_support(tmp_path):
    n = [rec(str(i), scope="native", mech="m%d" % i, verdict="NOT_SUPPORTED") for i in range(2)]
    assert rank.stagnation(ledger.load(fresh(tmp_path, n)))["stagnant"] is False
    p2 = tmp_path / "b"
    p2.mkdir()
    n3 = n + [rec("9", scope="native", mech="m9", verdict="NOT_SUPPORTED")]
    assert rank.stagnation(ledger.load(fresh(p2, n3)))["stagnant"] is True
    p3 = tmp_path / "c"
    p3.mkdir()
    assert rank.stagnation(ledger.load(fresh(p3, n3 + [rec("10", scope="native", mech="m10")])))["stagnant"] is False


def test_propose_is_deterministic_and_never_submits(tmp_path):
    chain = ledger.load(SEED / "ledger.jsonl")
    cat = json.loads((SEED / "catalog.json").read_text())
    a, b = propose.propose(chain, cat), propose.propose(chain, cat)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert a["specs"] and all(s["submits_compute"] is False and s["never_repeat_checked"] for s in a["specs"])
    banned = set(a["banned"])
    assert not any(s["mechanism"] in banned for s in a["specs"])
    assert all(s["mechanism"] != "copy_derive_weight_plus_rehearsal" for s in a["specs"])  # already running natively


def test_baselines_are_not_hypotheses(tmp_path):
    base = [rec("b%d" % i, scope="native", mech="plain", bn="x%d" % i, verdict="NOT_SUPPORTED", baseline=True) for i in range(4)]
    chain = ledger.load(fresh(tmp_path, base))
    assert rank.never_repeat(chain) == []
    assert rank.stagnation(chain)["completed_native"] == 0 and rank.stagnation(chain)["stagnant"] is False


def test_infrastructure_failure_is_not_a_result(tmp_path):
    chain = ledger.load(fresh(tmp_path, [rec("p", scope="native", mech="m", verdict="PENDING"),
                                         rec("f", scope="native", mech="m", verdict="FAILED_GATE", infrastructure=True)]))
    assert rank.never_repeat(chain) == []
    assert rank.stagnation(chain)["completed_native"] == 0
    cat = {"m": {"family": "f", "targets": ["b"], "est_cost_s": 10}}
    assert [c["mechanism"] for c in rank.priorities(chain, cat)] == ["m"]   # no longer pending, eligible to run again


def test_seed_ledger_is_valid_and_matches_documented_facts():
    chain = ledger.load(SEED / "ledger.jsonl")
    ids = {r["id"]: r for r in chain}
    assert ids["native_campaign_v1"]["verdict"] == "PENDING"
    assert ids["native_campaign_v1_attempt1"]["infrastructure"] is True
    assert ids["native_v31_letter"]["baseline"] is True and ids["native_v31_letter"]["value"] == 0.246
    assert rank.stagnation(chain)["stagnant"] is False and rank.stagnation(chain)["completed_native"] == 1
    assert "plain_trace_ce" not in rank.never_repeat(chain)
    assert ids["native_laneD"]["value"] == 0.2419 and ids["native_laneD"]["chance"] == 0.25
    assert all(r["scope"] == "standin" for r in chain if r["id"].startswith(("gapa_", "gapb_")))
    assert set(rank.never_repeat(chain)) >= {"choice_aux", "scheduled_sampling", "answer_letter_weighting", "full_dose_rehearsal"}


def test_no_emdash_and_no_network_imports():
    for f in (ROOT / "vincent" / "research_ledger").glob("*.py"):
        t = f.read_text()
        assert "\u2014" not in t
        for bad in ("import requests", "import urllib", "import socket", "import subprocess", "import torch"):
            assert bad not in t
