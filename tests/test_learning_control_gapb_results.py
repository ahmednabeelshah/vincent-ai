"""Committed results of the pre-registered gap study round B (free GitHub CPU, stand-in testbed): completeness, determinism against gapA and the pre-registered verdicts."""
import json
from pathlib import Path

from vincent.learning_control import gapb as B
from vincent.learning_control import gapb_aggregate as GA

ROOT = Path(__file__).resolve().parents[1]
RECS = json.loads((ROOT / "experiments/learning_control/results/gapb_gapB.json").read_text())
GAPA = json.loads((ROOT / "experiments/learning_control/results/gap_gapA.json").read_text())
MANIFEST = json.loads((ROOT / "experiments/learning_control/GAPB_RUN.json").read_text())


def test_all_manifest_cells_ran_exactly_once_and_failed_experiments_are_absent():
    keys = [(r["protocol"], r["arm"], r["seed"]) for r in RECS]
    assert len(keys) == len(set(keys)) == 106
    want = {(c["protocol"], a, s) for c in MANIFEST["cells"] for a in c["arms"] for s in c["seeds"]}
    assert set(keys) == want and all(k[1] not in ("choice_aux", "W", "S", "R") for k in keys)


def test_control_is_deterministic_against_gapa():
    a = GA.by_arm(RECS, "native160")["control"]
    old = {r["seed"]: r for r in GAPA if r["protocol"] == "native160" and r["arm"] == "control"}
    for s in range(5):
        assert a[s]["final"]["tf"]["content_acc"] == old[s]["final"]["tf"]["content_acc"]
        assert a[s]["final"]["tf"]["token_acc"] == old[s]["final"]["tf"]["token_acc"]


def test_preregistered_native160_verdicts():
    arms = GA.by_arm(RECS, "native160")
    v = {a: GA.verdict(arms, a, 5) for a in ("W5", "C", "D", "A")}
    assert {a: x["status"] for a, x in v.items()} == {"W5": "NOT_SUPPORTED", "C": "SUPPORTED", "D": "SUPPORTED", "A": "NOT_SUPPORTED"}
    assert 0.02 < v["W5"]["mean_gain"] < 0.03 and v["W5"]["checks"]["margin_seeds"] and all(v["W5"]["guards"].values())    # a near miss: the mean gain is below the 0.03 bar
    assert v["C"]["mean_gain"] > 0.05 and v["D"]["mean_gain"] > 0.07
    assert v["C"]["mean_template_delta"] > -0.03 and v["D"]["mean_template_delta"] > -0.03                                    # the format guard holds, narrowly for C
    assert abs(v["A"]["mean_gain"]) < 0.01 and abs(v["A"]["mean_margin_vs_null"]) < 0.01                                      # the answer letter stays at chance
    # format is bought: format_exact falls and whole row correctness does not move
    assert v["C"]["mean_format_exact_delta"] < -0.05 and v["D"]["mean_format_exact_delta"] < -0.05
    assert abs(v["C"]["mean_content_exact_delta"]) < 0.01 and abs(v["D"]["mean_content_exact_delta"]) < 0.01


def test_preregistered_bank_verdicts_banks_not_shown_useful():
    n16 = GA.bank_verdict(GA.by_arm(RECS, "native160"), 5)
    assert n16["status"] == "BANKS_NOT_SHOWN_USEFUL"
    assert 0.02 < n16["nobank"]["control_minus_arm_content_acc"] < 0.03 and n16["bankperm"]["control_minus_arm_content_acc"] > 0.03
    assert all(x > 0 for x in n16["nobank"]["per_seed"] + n16["bankperm"]["per_seed"])
    assert abs(n16["bankre"]["control_minus_arm_content_acc"]) < 0.01          # other random banks are as good: the specific weights do not matter here
    lg = GA.bank_verdict(GA.by_arm(RECS, "long"), 3)
    assert lg["status"] == "BANKS_NOT_SHOWN_USEFUL" and lg["posthoc_control_minus_ablated_content_acc"]["none"] > 0.1


def test_preregistered_long_and_continual_verdicts():
    lg = GA.by_arm(RECS, "long")
    k, w = GA.verdict(lg, "K", 3), GA.verdict(lg, "W5", 3)
    assert k["status"] == "SUPPORTED" and k["mean_gain"] > 0.04 and k["mean_margin_vs_null"] > 0.09 and all(g > 0 for g in k["gain_per_seed"])
    assert w["status"] == "NOT_SUPPORTED" and w["mean_gain"] < 0.03
    assert max(GA.get(lg["K"][s], "letter_acc_given_gold") for s in range(3)) < 0.4         # still far from solved
    ct = GA.by_arm(RECS, "continual160")
    r1, r4 = GA.verdict(ct, "R1", 5), GA.verdict(ct, "R4", 5)
    assert r1["status"] == r4["status"] == "SUPPORTED" and r1["mean_gain"] > 0.13 and r4["mean_gain"] > 0.22
    assert 0.03 < r1["mean_margin_vs_null"] < 0.05 and r4["mean_margin_vs_null"] > 0.07          # most of the retained accuracy is shared with the response swapped null
    assert r4["mean_A_forgetting_arm"] < 0 < r4["mean_A_forgetting_control"]
