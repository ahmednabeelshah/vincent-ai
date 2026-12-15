"""Adversarial tests: false verification, verifier crashes and diagnostic leakage."""
from __future__ import annotations

import pytest

from vincent.neural_fusion.v11_reasoning import (
    ExactMathVerifier,
    FinancialInvariantVerifier,
    LogicAndConstraintVerifier,
    V11ReasoningEngine,
    ReasoningConfig,
)


def test_no_ground_truth_never_verifies():
    out = ExactMathVerifier().verify("q", "2+2 = 4\nANSWER: 4", {})
    assert not out.verified


@pytest.mark.parametrize("bad", ["NaN", "sNaN", "Infinity", "-Infinity", "1E999999999"])
def test_financial_rejects_nonfinite_and_exponent_bombs(bad):
    spec = {"invariant": "net_pnl", "entry": 100, "exit": 110, "qty": 1, "fee_rate": "0.001"}
    out = FinancialInvariantVerifier().verify("q", f"ANSWER: {bad}", spec)
    assert not out.verified


@pytest.mark.parametrize("spec", [
    {"invariant": "profit_factor", "gross_win": 10, "gross_loss": 0},
    {"invariant": "position_size", "equity": 1000, "risk_pct": "0.01"},          # missing key
    {"invariant": "position_size", "equity": 1000, "risk_pct": "0.01", "stop_dist": 0},
    {"invariant": "net_pnl", "entry": 100, "exit": 110, "qty": 1, "fee_rate": "0.001", "side": "sideways"},
    {"invariant": "net_pnl", "entry": 100, "exit": 110, "qty": -1, "fee_rate": "0.001"},
    {"invariant": "unknown"},
])
def test_financial_bad_specs_fail_closed_without_raising(spec):
    assert not FinancialInvariantVerifier().verify("q", "ANSWER: 1", spec).verified


def test_logic_verifier_refuses_vacuous_specs():
    lv = LogicAndConstraintVerifier()
    assert not lv.verify("q", "ANSWER: anything", {"mode": "exact_token"}).verified
    assert not lv.verify("q", '{"a": 1}', {"mode": "json_schema"}).verified          # no required_keys
    assert not lv.verify("q", "[1]", {"mode": "json_schema", "required_keys": ["a"]}).verified


def test_diagnostics_do_not_leak_ground_truth():
    spec = {"invariant": "position_size", "equity": 1000, "risk_pct": "0.01", "stop_dist": 4}
    out = FinancialInvariantVerifier().verify("q", "ANSWER: 99", spec)
    assert "2.5" not in " ".join(out.diagnostics)
    mv = ExactMathVerifier().verify("q", "ANSWER: 41", {"expression": "6*7"})
    assert "42" not in " ".join(mv.diagnostics) and "delta" not in " ".join(mv.diagnostics)


def test_engine_survives_crashing_verifier_and_never_accepts_it():
    class Boom(ExactMathVerifier):
        def verify(self, prompt, response, spec):
            raise RuntimeError("boom")
    eng = V11ReasoningEngine(lambda p, t, i: "ANSWER: 1", verifiers={"exact_math": Boom()},
                             config=ReasoningConfig())
    tr = eng.solve("What is 1?", verification_spec={"verifier": "exact_math", "expected": "1"})
    assert not tr.final_verification.verified and tr.abstained


def test_self_correction_cannot_downgrade_a_verified_answer():
    calls = []
    def gen(p, t, i):
        calls.append(i)
        return "ANSWER: 42" if i == 0 else "ANSWER: 0"
    eng = V11ReasoningEngine(gen)
    tr = eng.solve("6*7?", verification_spec={"verifier": "exact_math", "expression": "6*7"})
    assert tr.final_answer == "42" and tr.final_verification.verified and tr.correction_rounds_used == 0
