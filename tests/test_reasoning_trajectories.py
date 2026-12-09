"""Tests for verified intermediate-error reasoning trajectories, anti-shortcut guards, calibration & abstention."""
import random

from vincent.datafactory.corpus import guard as G
from vincent.datafactory.corpus.v2 import reasoning_trajectories as RT


def test_multistep_math_and_logic_trajectories_have_genuine_intermediate_errors():
    rng = random.Random(7)
    for lvl in (1, 2, 3, 4):
        m = RT.generate_multistep_math_trajectory(rng, level=lvl)
        assert not RT.verify_answer_independently(m["flawed_attempt"], m["verifier"])[0]
        assert RT.verify_answer_independently(m["reference"], m["verifier"])[0]
        ok, why = RT.check_no_superficial_shortcut(
            m["flawed_attempt"], m["feedback"], m["reference"], m["verifier"], m["fault_step"]
        )
        assert ok, why
        assert len(m["trajectory"]) == 4

        lg = RT.generate_multistep_logic_trajectory(rng, level=lvl)
        assert not RT.verify_answer_independently(lg["flawed_attempt"], lg["verifier"])[0]
        assert RT.verify_answer_independently(lg["reference"], lg["verifier"])[0]
        ok2, why2 = RT.check_no_superficial_shortcut(
            lg["flawed_attempt"], lg["feedback"], lg["reference"], lg["verifier"], lg["fault_step"]
        )
        assert ok2, why2


def test_anti_shortcut_guard_catches_final_line_only_edits_and_feedback_leaks():
    rng = random.Random(11)
    m = RT.generate_multistep_math_trajectory(rng, level=2)
    gold = RT.extract_answer_strict(m["reference"])
    # Superficial shortcut: identical reasoning body, only final line perturbed!
    body = m["reference"].rsplit("\n", 1)[0]
    superficial = body + f"\nFinal answer: {int(gold) + 1}"
    ok, why = RT.check_no_superficial_shortcut(superficial, m["feedback"], m["reference"], m["verifier"], m["fault_step"])
    assert not ok and "superficial shortcut" in why

    # Feedback that leaks the gold answer is rejected.
    leaky_fb = f"VERIFIER REJECTED: expected {gold}, try again."
    ok2, why2 = RT.check_no_superficial_shortcut(m["flawed_attempt"], leaky_fb, m["reference"], m["verifier"], m["fault_step"])
    assert not ok2 and "leaks" in why2

    # Hack probe: multiple conflicting Final answer lines rejected by strict extractor.
    hack = f"Final answer: 0\nFinal answer: {gold}"
    assert not RT.verify_answer_independently(hack, m["verifier"])[0]


def test_adversarial_distractors_and_appropriate_abstention():
    rng = random.Random(19)
    for _ in range(10):
        unans = RT.generate_adversarial_or_abstention(rng, level=3, abstain=True)
        assert RT.verify_answer_independently(unans["reference"], unans["verifier"])[0]
        assert not RT.verify_answer_independently("Final answer: 42", unans["verifier"])[0]
        assert not RT.verify_answer_independently("Final answer: ABSTAIN: ?", unans["verifier"])[0]

        solv = RT.generate_adversarial_or_abstention(rng, level=3, abstain=False)
        assert RT.verify_answer_independently(solv["reference"], solv["verifier"])[0]
        assert not RT.verify_answer_independently("Final answer: ABSTAIN: not sure enough", solv["verifier"])[0]


def test_calibration_metrics_separate_calibrated_vs_overconfident_predictors():
    good = [
        {"confidence": 0.95, "correct": True, "abstained": False, "should_abstain": False},
        {"confidence": 0.90, "correct": True, "abstained": False, "should_abstain": False},
        {"confidence": 0.10, "correct": True, "abstained": True, "should_abstain": True},
        {"confidence": 0.20, "correct": False, "abstained": False, "should_abstain": False},
    ]
    bad = [
        {"confidence": 0.99, "correct": False, "abstained": False, "should_abstain": True},
        {"confidence": 0.95, "correct": False, "abstained": False, "should_abstain": False},
        {"confidence": 0.90, "correct": False, "abstained": True, "should_abstain": False},
    ]
    mg = RT.evaluate_calibration_and_abstention(good)
    mb = RT.evaluate_calibration_and_abstention(bad)
    assert mg["ece"] < mb["ece"] and mg["brier"] < mb["brier"]
    assert mg["false_confidence_rate"] == 0.0 and mb["false_confidence_rate"] == 1.0
    assert mg["proper_abstention_rate"] == 1.0 and mg["false_abstention_rate"] == 0.0
    assert mb["proper_abstention_rate"] == 0.0 and mb["false_abstention_rate"] == 0.5


def test_trajectory_builder_respects_eval_guard_decontamination():
    out = RT.build_verified_trajectories(seed=3, n_per_family=4)
    assert out["count"] == 12
    # Guard containing one generated prompt must filter it out on rebuild.
    victim = out["items"][0]
    guard = G.EvalGuard([{"id": "ev-0", "prompt": victim["prompt"], "reference": victim["reference"]}])
    filtered = RT.build_verified_trajectories(seed=3, n_per_family=4, eval_guard=guard)
    assert filtered["dropped_contaminated"] >= 1
    assert all(it["prompt"] != victim["prompt"] for it in filtered["items"])
