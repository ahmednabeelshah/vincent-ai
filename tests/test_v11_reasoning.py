"""Adversarial & integration test suite for Vincent AI V11 reasoning & self-correction."""
from __future__ import annotations

import contextlib
from fractions import Fraction

from vincent.neural_fusion.v11_reasoning import (
    CalibratedAbstentionGate,
    ExactMathVerifier,
    FinancialInvariantVerifier,
    LogicAndConstraintVerifier,
    ReasoningConfig,
    V11ReasoningEngine,
    beta_posterior_gt_half,
    plurality_vote,
    safe_eval_arithmetic,
)


@contextlib.contextmanager
def _raises(exc_type, match: str = ""):
    try:
        yield
    except exc_type as exc:
        if match and match.lower() not in str(exc).lower():
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}")
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def test_safe_eval_arithmetic_exact_and_dos_guards():
    assert safe_eval_arithmetic("(17 * 23 + 7) % 13") == Fraction((17 * 23 + 7) % 13)
    assert safe_eval_arithmetic("1/3 + 2/3") == Fraction(1)
    with _raises(ValueError, "exponent"):
        safe_eval_arithmetic("2 ** 100000")
    with _raises(ValueError, "unsupported"):
        safe_eval_arithmetic("__import__('os').system('echo pwned')")
    with _raises(ZeroDivisionError):
        safe_eval_arithmetic("10 / (5 - 5)")
    with _raises(ValueError, "ast node cap"):
        safe_eval_arithmetic(" + ".join(["1"] * 120), max_nodes=40)


def test_independent_verifiers_catch_false_reasoning_and_verify_invariants():
    mv = ExactMathVerifier()
    bad = mv.verify("Compute 14*3-5", "14*3 = 42, 42+5 = 47\nANSWER: 47", {"expression": "14*3-5"})
    assert not bad.verified and bad.score < 0.5
    good_eq = mv.verify("Solve 3x + 7 = 28", "3x = 21\nANSWER: 7", {"linear_equation": {"a": 3, "b": 7, "c": 28}})
    assert good_eq.verified and good_eq.score == 1.0
    sloppy = mv.verify("Check", "2 + 2 = 9\nANSWER: 7", {"linear_equation": {"a": 3, "b": 7, "c": 28}})
    assert (not sloppy.verified) and sloppy.score == 0.85 and sloppy.diagnostics  # correct answer but wrong inline step: never "verified"

    fv = FinancialInvariantVerifier()
    spec_pnl = {"verifier": "financial_invariant", "invariant": "net_pnl", "entry": 100, "exit": 120, "qty": 5, "fee_rate": "0.001"}
    assert not fv.verify("PnL?", "ANSWER: 100.0", spec_pnl).verified
    assert fv.verify("PnL?", "ANSWER: 98.90", spec_pnl).verified

    lv = LogicAndConstraintVerifier()
    js_spec = {"verifier": "logic_and_constraint", "mode": "json_schema", "required_keys": ["status", "risk"], "forbidden_words": ["maybe"]}
    assert not lv.verify("JSON", '{"status": "maybe", "risk": 0.02}', js_spec).verified
    assert lv.verify("JSON", '{"status": "ok", "risk": 0.02}', js_spec).verified


def test_retention_preserving_self_correction_and_anti_sycophancy():
    def already_correct_gen(prompt: str, temp: float, seed: int) -> str:
        return "3 * 7 = 21, 21 + 7 = 28\nANSWER: 7"

    eng_keep = V11ReasoningEngine(already_correct_gen, config=ReasoningConfig(effort="medium"))
    tr_keep = eng_keep.solve("Solve 3x + 7 = 28", verification_spec={"verifier": "exact_math", "linear_equation": {"a": 3, "b": 7, "c": 28}})
    assert tr_keep.final_verification.verified and tr_keep.final_answer == "7"
    assert tr_keep.preserved_verified_initial is True
    assert tr_keep.correction_rounds_used == 0

    def self_correcting_gen(prompt: str, temp: float, seed: int) -> str:
        if "Independent verifier diagnostics:" in prompt:
            return "Fixed sign error: 100 - 1.1 = 98.9\nANSWER: 98.9"
        return "Forgot fees: (120 - 100) * 5 = 100\nANSWER: 100"

    eng_fix = V11ReasoningEngine(self_correcting_gen, config=ReasoningConfig(effort="low"))
    spec = {"verifier": "financial_invariant", "invariant": "net_pnl", "entry": 100, "exit": 120, "qty": 5, "fee_rate": "0.001"}
    tr_fix = eng_fix.solve("Compute exact net PnL.", verification_spec=spec)
    assert not tr_fix.initial_verification.verified
    assert tr_fix.final_verification.verified and tr_fix.final_answer == "98.9"
    assert tr_fix.accepted_revisions == 1 and tr_fix.abstained is False

    def degrading_gen(prompt: str, temp: float, seed: int) -> str:
        if "Independent verifier diagnostics:" in prompt:
            return "Sorry I have no idea."
        return "ANSWER: 100"

    eng_rej = V11ReasoningEngine(degrading_gen, config=ReasoningConfig(effort="low", require_verification_for_accept=True))
    tr_rej = eng_rej.solve("Compute exact net PnL.", verification_spec=spec)
    assert tr_rej.rejected_revisions == 1 and tr_rej.accepted_revisions == 0
    assert tr_rej.abstained is True and tr_rej.final_response == "ABSTAIN"


def test_calibrated_abstention_gate_and_adaptive_voting():
    ans, k, n = plurality_vote(["12", "12.0", "12.00", "9"])
    assert ans == "12" and k == 3 and n == 4
    assert beta_posterior_gt_half(4, 4) > 0.90

    gate = CalibratedAbstentionGate(threshold=0.5)
    stats = gate.fit(
        [0.95, 0.90, 0.85, 0.80, 0.30, 0.25, 0.20, 0.15],
        [True, True, True, True, False, False, False, False],
        ood_confidences=[0.20, 0.35, 0.45, 0.55],
        max_ood_accept_rate=0.10,
    )
    assert stats["threshold"] > 0.5
    abstain_low, _ = gate.should_abstain(0.25, verified=False)
    abstain_verified, _ = gate.should_abstain(0.25, verified=True)
    assert abstain_low is True and abstain_verified is False


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
