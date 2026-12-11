from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import random

import pytest

from vincent.distill_xarch.analysis import (CapabilityRouter, ReliabilityCalibrator, calibrated_weights, disagreement_report,
                                            ece, evaluate_calibration, fit_calibrators, grade, wilson_lower)
from vincent.distill_xarch.experiment import cached_pipeline
from vincent.distill_xarch.verify import exact_answer_verifier


@pytest.fixture(scope="module")
def graded():
    world, prep, _ = cached_pipeline(0)
    items = world.by_id
    split = lambda s: grade([r for r in prep["records"] if items[r.item_id].split == s], items, exact_answer_verifier)
    return {"validation": split("validation"), "train": split("train"), "test": split("test")}


def test_disagreement_matrix_and_contested_items(graded):
    rep = disagreement_report(graded["validation"])
    m, ts = rep["agreement_matrix"], rep["teachers"]
    assert set(ts) == {"teacher-alpha", "teacher-beta", "teacher-spoof", "teacher-untrained"}
    for a in ts:
        for b in ts:
            assert m[a][b] == m[b][a]
        assert m[a][a] in (1.0, None)
    assert m["teacher-alpha"]["teacher-beta"] < 1.0                     # noisy-on-different-families teachers disagree
    assert rep["n_contested"] > 0 and rep["n_contested"] < rep["n_items"]
    for iid in rep["contested_items"]:
        v = rep["items"][iid]
        assert v["n_answering"] >= 2 and (v["tie"] or v["support"] <= 0.5)
    # consensus is less trustworthy where teachers disagree
    assert rep["consensus_accuracy_uncontested"] > rep["consensus_accuracy_contested"]


def test_router_uses_measured_validation_accuracy(graded):
    r = CapabilityRouter().fit(graded["validation"])
    assert r.route("add") == "teacher-alpha" and r.route("sub") == "teacher-beta"
    for fam, per in r.table.items():                                    # the choice is the measured argmax
        assert per[r.best[fam]]["wilson_lower"] == max(v["wilson_lower"] for v in per.values())
    shuffled = list(graded["validation"])
    random.Random(3).shuffle(shuffled)
    assert CapabilityRouter().fit(shuffled).best == r.best             # order / registration independent
    # the validation choice transfers to held-out test items
    acc = lambda fam, t: (lambda xs: sum(xs) / len(xs))([g.correct for g in graded["test"]
                                                          if g.record.family == fam and g.record.provenance.teacher_id == t])
    for fam in ("add", "sub"):
        others = [t for t in r.table[fam] if t != r.route(fam)]
        assert all(acc(fam, r.route(fam)) > acc(fam, t) for t in others)
    assert r.route("unseen-family") == r.overall_best


def test_router_not_fooled_by_tiny_samples():
    assert wilson_lower(1, 1) < wilson_lower(18, 20)                    # 1/1 does not beat 18/20


def test_calibration_reduces_heldout_ece_and_weights_track_correctness(graded):
    cals = fit_calibrators(graded["validation"], feature="combined")
    held = graded["train"] + graded["test"]
    ev = evaluate_calibration(held, cals)
    assert ev["n"] == len(held) and ev["ece_calibrated"] < ev["ece_raw"]
    w = calibrated_weights(held, cals)
    assert all(0.0 < x < 1.0 for x in w.values())
    good = [w[id(g.record)] for g in held if g.correct]
    bad = [w[id(g.record)] for g in held if not g.correct]
    assert sum(good) / len(good) > sum(bad) / len(bad) + 0.2


def test_reliability_calibrator_unit():
    conf = [0.95] * 10 + [0.55] * 10
    out = [True] * 9 + [False] + [True] * 2 + [False] * 8
    c = ReliabilityCalibrator(n_bins=5, feature="seq_prob").fit(conf, out)
    assert c.predict(0.95) == pytest.approx(10 / 12) and c.predict(0.55) == pytest.approx(3 / 12)
    assert ece([c.predict(x) for x in conf], out) < ece(conf, out)
