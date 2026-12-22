"""Committed results of the pre-registered gap study gapA (free GitHub CPU, stand-in testbed). Checks completeness, the native regime match and the pre-registered verdicts."""
import json
from pathlib import Path

from vincent.learning_control import gap_aggregate as GA
from vincent.learning_control.gap import MODES, NULL_OF

ROOT = Path(__file__).resolve().parents[1]
RECS = json.loads((ROOT / "experiments" / "learning_control" / "results" / "gap_gapA.json").read_text())
MANIFEST = json.loads((ROOT / "experiments" / "learning_control" / "GAP_RUN.json").read_text())


def test_all_manifest_cells_ran_exactly_once_and_choice_aux_is_absent():
    keys = [(r["protocol"], r["arm"], r["seed"]) for r in RECS]
    assert len(keys) == len(set(keys)) == 48
    want = {(c["protocol"], a, s) for c in MANIFEST["cells"] for a in c["arms"] for s in c["seeds"]}
    assert set(keys) == want and all(k[1] != "choice_aux" for k in keys)
    assert set(a for _, a, _ in keys) <= set(MODES)


def test_control_matches_the_native_regime():
    arms = GA.by_arm(RECS, "native160")
    c = [arms["control"][s]["final"]["tf"] for s in range(5)]
    assert all(0.70 < x["token_acc"] < 0.82 for x in c)       # native control 0.7606
    assert all(x["exact_tf"] <= 0.01 for x in c)               # native exact 0
    assert all(0.2 < x["letter_acc_given_gold"] < 0.3 for x in c)   # native letter at chance


def test_preregistered_verdicts_none_supported_and_reasons():
    arms = GA.by_arm(RECS, "native160")
    v = {a: GA.verdict(arms, a) for a in NULL_OF}
    assert {a: x["status"] for a, x in v.items()} == {"W": "NOT_SUPPORTED", "S": "NOT_SUPPORTED", "K": "NOT_SUPPORTED", "R": "NOT_SUPPORTED"}
    # W: content accuracy gain over control and over its shuffled null, on every seed, but the template accuracy guard fails
    assert v["W"]["mean_gain"] >= 0.03 and all(g > 0 for g in v["W"]["gain_per_seed"]) and all(g > 0 for g in v["W"]["margin_per_seed"])
    assert v["W"]["guards"]["template_not_worse"] is False and v["W"]["mean_template_delta"] < -0.1
    # S lowers content accuracy, K does nothing for the letter lookup, R improves retention equally with shuffled labels and costs content accuracy
    assert v["S"]["mean_gain"] < 0 and abs(v["K"]["mean_gain"]) < 0.03 and abs(v["K"]["mean_margin_vs_null"]) < 0.01
    assert v["R"]["mean_margin_vs_null"] < 0.05 and v["R"]["guards"]["content_not_worse"] is False


def test_long_horizon_curve_orders_emergence_and_generation_stays_near_chance():
    arms = GA.by_arm(RECS, "long")
    recs = [arms["control"][s] for s in range(3)]
    last = [r["history"][-1] for r in recs]
    assert all(h["examples_seen"] == 48000 and h["tf"]["token_acc"] > 0.95 for h in last)
    # the letter lookup is the last capability to emerge: at chance until at least 20k examples, copy and template far earlier
    mid = [next(h for h in r["history"] if h["examples_seen"] == 20480) for r in recs]
    assert all(h["tf"]["acc_by_class"]["template"] > 0.98 and h["tf"]["acc_by_class"]["number_copy"] > 0.85 and h["tf"]["letter_acc_given_gold"] < 0.3 for h in mid)
    assert all(h["v2_generation"]["valid_format_rate"] == 1.0 and h["v2_generation"]["task_accuracy"] < 0.35 for h in last)
