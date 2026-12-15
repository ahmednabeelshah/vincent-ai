"""Vincent AI V11 — Retention-Aware Advanced Reasoning, Independent Verification & Self-Correction.

Replaces circular LLM-as-a-judge checks with independent deterministic verifiers
and enforces monotone verification-gated self-correction:

1. Safe AST arithmetic & exact rational/Decimal equation verifiers (DoS-bounded).
2. Propositional logic, JSON-schema, and financial/trading invariant verifiers.
3. Adaptive Beta-posterior self-consistency (compatible with ``vincent.engine.reasoning``).
4. Genuine retention-preserving self-correction:
   - Never overwrites an already-verified correct draft (anti-sycophancy / anti-flip).
   - Generates concrete diagnostic critiques pinpointing the exact failed invariant.
   - Accepts a revised answer ONLY when verification score strictly improves.
5. Calibration-only Platt scaling & abstention gate to suppress wrong/OOD acceptance.
"""
from __future__ import annotations

import ast
import json
import math
import operator
import re
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "VerificationOutcome",
    "ReasoningTrace",
    "ReasoningConfig",
    "safe_eval_arithmetic",
    "extract_answer_value",
    "IndependentVerifier",
    "ExactMathVerifier",
    "FinancialInvariantVerifier",
    "LogicAndConstraintVerifier",
    "CalibratedAbstentionGate",
    "beta_posterior_gt_half",
    "canonicalize_answer",
    "plurality_vote",
    "V11ReasoningEngine",
]

_ANSWER_RE = re.compile(r"(?m)^ANSWER:\s*(.+?)\s*$")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}

EFFORT_BUDGETS: Dict[str, Dict[str, Any]] = {
    "low": {"max_samples": 2, "min_samples": 1, "max_correct_rounds": 1, "tau": 0.85, "decompose": False},
    "medium": {"max_samples": 4, "min_samples": 2, "max_correct_rounds": 2, "tau": 0.90, "decompose": True},
    "high": {"max_samples": 7, "min_samples": 2, "max_correct_rounds": 3, "tau": 0.95, "decompose": True},
}


@dataclass(frozen=True)
class VerificationOutcome:
    """Structured result from an independent deterministic verifier."""

    verified: bool
    score: float
    extracted_answer: Optional[str]
    diagnostics: Tuple[str, ...]
    verifier_name: str


@dataclass
class ReasoningTrace:
    """Auditable multi-step reasoning, verification, and self-correction trace."""

    prompt: str
    effort: str
    subproblems: List[str]
    initial_draft: str
    initial_verification: VerificationOutcome
    final_response: str
    final_answer: Optional[str]
    final_verification: VerificationOutcome
    abstained: bool
    calibrated_confidence: float
    samples_used: int
    correction_rounds_used: int
    accepted_revisions: int
    rejected_revisions: int
    preserved_verified_initial: bool
    round_log: List[Dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ReasoningConfig:
    effort: str = "medium"
    abstention_threshold: float = 0.55
    require_verification_for_accept: bool = False
    max_ast_nodes: int = 96
    max_exponent: int = 32
    max_prompt_chars: int = 16000


def safe_eval_arithmetic(expr: str, *, max_nodes: int = 96, max_exponent: int = 32) -> Fraction:
    """Exact AST rational evaluator with strict node, bit-width, and exponent DoS guards."""
    cleaned = expr.strip().replace("^", "**")
    if not cleaned or len(cleaned) > 512:
        raise ValueError("Expression empty or too long")
    tree = ast.parse(cleaned, mode="eval")
    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > max_nodes:
        raise ValueError(f"Expression exceeds AST node cap ({node_count} > {max_nodes})")

    def _ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            val = node.value
            if isinstance(val, float) and not math.isfinite(val):
                raise ValueError("Non-finite constant")
            return Fraction(str(val))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            a, b = _ev(node.left), _ev(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
                raise ZeroDivisionError("Division by zero")
            if isinstance(node.op, ast.Pow):
                if b.denominator != 1 or abs(b.numerator) > max_exponent:
                    raise ValueError("Unsupported or oversized exponent")
                if abs(a.numerator) > 10**6 or abs(a.denominator) > 10**6:
                    raise ValueError("Base too large for bounded exact power")
                return a ** int(b.numerator)
            if isinstance(node.op, ast.FloorDiv):
                return Fraction(a // b)
            if isinstance(node.op, ast.Mod):
                return Fraction(a % b)
            res = _BIN_OPS[type(node.op)](a, b)
            if res.numerator.bit_length() > 4096 or res.denominator.bit_length() > 4096:
                raise ValueError("Intermediate rational overflow")
            return res
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    return _ev(tree.body)


def extract_answer_value(text: str) -> Optional[str]:
    """Extract canonical answer from ANSWER: line or \\boxed{...}."""
    if not text or not text.strip():
        return None
    m_ans = _ANSWER_RE.findall(text)
    if m_ans:
        return m_ans[-1].strip()
    m_box = _BOXED_RE.findall(text)
    if m_box:
        return m_box[-1].strip()
    return None


def _parse_rational(raw: str) -> Optional[Fraction]:
    s = raw.strip().replace(",", "").replace("$", "").replace("%", "").strip()
    if not s:
        return None
    try:
        if "/" in s and not any(c in s for c in "+*()"):
            parts = s.split("/")
            if len(parts) == 2:
                return Fraction(Decimal(parts[0].strip())) / Fraction(Decimal(parts[1].strip()))
        return Fraction(Decimal(s))
    except (InvalidOperation, ZeroDivisionError, ValueError):
        try:
            return safe_eval_arithmetic(s)
        except Exception:
            return None


def canonicalize_answer(ans: Optional[str]) -> str:
    if ans is None:
        return ""
    r = _parse_rational(ans)
    if r is not None:
        return f"{r.numerator}/{r.denominator}"
    return " ".join(str(ans).lower().replace(",", "").strip(" .$").split())


def beta_posterior_gt_half(k: int, n: int, grid: int = 1000) -> float:
    """Posterior P(Beta(k+1, n-k+1) > 0.5) via log-space quadrature (no SciPy)."""
    if n <= 0 or k < 0 or k > n:
        return 0.0
    xs = np.linspace(1e-6, 1.0 - 1e-6, grid)
    lp = k * np.log(xs) + (n - k) * np.log1p(-xs)
    p = np.exp(lp - lp.max())
    return float(p[xs > 0.5].sum() / p.sum())


def plurality_vote(answers: Sequence[Optional[str]]) -> Tuple[Optional[str], int, int]:
    """Plurality over canonicalized answers; ignores empty answers unless all are empty."""
    groups: Dict[str, List[str]] = {}
    for a in answers:
        c = canonicalize_answer(a)
        if not c:
            continue
        groups.setdefault(c, []).append(str(a))
    if not groups:
        return None, 0, len(answers)
    best_key = max(groups, key=lambda k: (len(groups[k]), k))
    return groups[best_key][0], len(groups[best_key]), len(answers)


class IndependentVerifier:
    """Base contract for non-circular deterministic answer verifiers."""

    name: str = "base"

    def verify(self, prompt: str, response: str, spec: Mapping[str, Any]) -> VerificationOutcome:
        raise NotImplementedError


class ExactMathVerifier(IndependentVerifier):
    """Independently verifies exact arithmetic expressions, linear equations, and step consistency."""

    name = "exact_math"

    def verify(self, prompt: str, response: str, spec: Mapping[str, Any]) -> VerificationOutcome:
        diags: List[str] = []
        ans = extract_answer_value(response)
        if ans is None:
            return VerificationOutcome(False, 0.0, None, ("Missing explicit 'ANSWER: <value>' line",), self.name)

        got = _parse_rational(ans)
        if got is None:
            return VerificationOutcome(False, 0.1, ans, (f"Answer {ans!r} is not a valid number/expression",), self.name)

        score = 0.25
        step_errors = 0
        for lhs, rhs in re.findall(r"([0-9][0-9\s+\-*/().^]{1,64})=\s*([+-]?\d+(?:\.\d+)?)", response):
            try:
                v_lhs = safe_eval_arithmetic(lhs)
                v_rhs = Fraction(Decimal(rhs))
                if abs(v_lhs - v_rhs) > Fraction(1, 10000):
                    step_errors += 1
                    diags.append(f"Arithmetic step error: {lhs.strip()} != {rhs.strip()} (exact={float(v_lhs):.6g})")
            except Exception:
                continue

        try:
            tol = Fraction(Decimal(str(spec.get("tolerance", "1e-4"))))
            if tol < 0 or tol > 1:
                raise ValueError("tolerance out of [0, 1]")
        except Exception:
            return VerificationOutcome(False, 0.0, ans, ("Invalid tolerance in verification spec",), self.name)
        if "expression" in spec:
            truth = safe_eval_arithmetic(str(spec["expression"]))
            if abs(got - truth) <= tol:
                return VerificationOutcome(step_errors == 0, 1.0 if step_errors == 0 else 0.85, ans, tuple(diags), self.name)
            diags.append("Final answer disagrees with the independently computed exact value")
            return VerificationOutcome(False, max(0.1, score - 0.1 * step_errors), ans, tuple(diags), self.name)

        if "linear_equation" in spec:
            a_c = Fraction(Decimal(str(spec["linear_equation"]["a"])))
            b_c = Fraction(Decimal(str(spec["linear_equation"]["b"])))
            c_c = Fraction(Decimal(str(spec["linear_equation"]["c"])))
            resid = abs(a_c * got + b_c - c_c)
            if resid <= tol:
                return VerificationOutcome(step_errors == 0, 1.0 if step_errors == 0 else 0.85, ans, tuple(diags), self.name)
            diags.append("Substituting the answer into the equation does not satisfy it")
            return VerificationOutcome(False, 0.2, ans, tuple(diags), self.name)

        if "expected" in spec:
            truth = _parse_rational(str(spec["expected"]))
            if truth is not None and abs(got - truth) <= tol:
                return VerificationOutcome(step_errors == 0, 1.0 if step_errors == 0 else 0.85, ans, tuple(diags), self.name)
            diags.append(f"Answer {ans} failed independent target check")
            return VerificationOutcome(False, 0.2, ans, tuple(diags), self.name)

        # No ground truth in the spec: format/step checks alone can never verify an answer.
        diags.append("No independent ground truth (expression/linear_equation/expected) in spec; answer unverified")
        return VerificationOutcome(False, 0.5 if step_errors == 0 else 0.15, ans, tuple(diags), self.name)


class FinancialInvariantVerifier(IndependentVerifier):
    """Exact Decimal accounting & risk-management invariant verifier for Trading Phase 1."""

    name = "financial_invariant"

    def verify(self, prompt: str, response: str, spec: Mapping[str, Any]) -> VerificationOutcome:
        ans = extract_answer_value(response)
        if ans is None:
            return VerificationOutcome(False, 0.0, None, ("Missing 'ANSWER: <number>' line",), self.name)
        try:
            got = Decimal(ans.replace(",", "").replace("$", "").replace("%", "").strip())
        except InvalidOperation:
            return VerificationOutcome(False, 0.1, ans, (f"Unparseable decimal answer: {ans!r}",), self.name)

        if not got.is_finite() or abs(got.adjusted()) > 40:
            return VerificationOutcome(False, 0.1, ans, ("Answer must be a finite, bounded decimal",), self.name)

        inv_type = spec.get("invariant")
        try:
            return self._check(inv_type, spec, got, ans)
        except (KeyError, InvalidOperation, ZeroDivisionError, ValueError, ArithmeticError) as exc:
            return VerificationOutcome(False, 0.0, ans, (f"Invalid financial verification spec: {type(exc).__name__}",), self.name)

    def _check(self, inv_type: Any, spec: Mapping[str, Any], got: Decimal, ans: str) -> VerificationOutcome:
        tol = Decimal(str(spec.get("tolerance", "0.001")))
        if not tol.is_finite() or tol < 0 or tol > 1:
            raise ValueError("tolerance out of range")
        diags: List[str] = []

        if inv_type == "net_pnl":
            entry = Decimal(str(spec["entry"]))
            exit_p = Decimal(str(spec["exit"]))
            qty = Decimal(str(spec["qty"]))
            fee_rate = Decimal(str(spec["fee_rate"]))
            if spec.get("side", "long") not in ("long", "short"):
                raise ValueError("side must be 'long' or 'short'")
            side = Decimal("1") if spec.get("side", "long") == "long" else Decimal("-1")
            if qty <= 0 or entry <= 0 or exit_p <= 0 or fee_rate < 0:
                raise ValueError("non-positive price/qty or negative fee")
            gross = side * (exit_p - entry) * qty
            fees = (entry * qty + exit_p * qty) * fee_rate
            expected = gross - fees
            if abs(got - expected) <= tol:
                return VerificationOutcome(True, 1.0, ans, (), self.name)
            diags.append("Net PnL mismatch: recompute gross P&L by side, then subtract entry+exit fees")
            return VerificationOutcome(False, 0.2, ans, tuple(diags), self.name)

        if inv_type == "position_size":
            equity = Decimal(str(spec["equity"]))
            risk_pct = Decimal(str(spec["risk_pct"]))
            stop_dist = Decimal(str(spec["stop_dist"]))
            if stop_dist <= 0:
                raise ValueError("stop_dist must be positive")
            expected = (equity * risk_pct) / stop_dist
            if got <= 0:
                diags.append("Position size must be strictly positive")
                return VerificationOutcome(False, 0.1, ans, tuple(diags), self.name)
            if abs(got - expected) <= tol:
                return VerificationOutcome(True, 1.0, ans, (), self.name)
            diags.append("Position sizing invariant failed: size must equal equity*risk_pct divided by stop distance")
            return VerificationOutcome(False, 0.2, ans, tuple(diags), self.name)

        if inv_type == "profit_factor":
            wins = Decimal(str(spec["gross_win"]))
            losses = abs(Decimal(str(spec["gross_loss"])))
            if losses <= 0 or wins < 0:
                raise ValueError("profit factor requires gross_loss != 0 and gross_win >= 0")
            expected = wins / losses
            if abs(got - expected) <= tol:
                return VerificationOutcome(True, 1.0, ans, (), self.name)
            diags.append("Profit factor mismatch: it is gross wins divided by absolute gross losses")
            return VerificationOutcome(False, 0.2, ans, tuple(diags), self.name)

        return VerificationOutcome(False, 0.0, ans, (f"Unsupported financial invariant: {inv_type!r}",), self.name)


class LogicAndConstraintVerifier(IndependentVerifier):
    """Verifies exact boolean/token logic conclusions and strict JSON/forbidden-word constraints."""

    name = "logic_and_constraint"

    def verify(self, prompt: str, response: str, spec: Mapping[str, Any]) -> VerificationOutcome:
        diags: List[str] = []
        mode = spec.get("mode", "exact_token")
        if mode == "json_schema":
            for w in spec.get("forbidden_words", ()):
                if w.lower() in response.lower():
                    diags.append(f"Response contains forbidden word: {w!r}")
            m = re.search(r"\{.*\}", response, re.DOTALL)
            if not m:
                diags.append("No JSON object found in response")
                return VerificationOutcome(False, 0.0, None, tuple(diags), self.name)
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError as exc:
                diags.append(f"Invalid JSON syntax: {exc.msg}")
                return VerificationOutcome(False, 0.1, None, tuple(diags), self.name)
            req = list(spec.get("required_keys", ()))
            if not req:
                return VerificationOutcome(False, 0.0, None, ("json_schema spec has no required_keys; cannot verify",), self.name)
            missing = [k for k in req if not isinstance(obj, dict) or k not in obj]
            if missing:
                diags.append(f"Missing required JSON keys: {missing}")
            if not isinstance(obj, dict):
                diags.append("JSON root must be an object")
            if not diags:
                return VerificationOutcome(True, 1.0, json.dumps(obj, sort_keys=True), (), self.name)
            present_ratio = (len(req) - len(missing)) / max(len(req), 1)
            return VerificationOutcome(False, round(0.5 * present_ratio, 3), None, tuple(diags), self.name)

        ans = extract_answer_value(response)
        if ans is None:
            return VerificationOutcome(False, 0.0, None, ("Missing 'ANSWER: <token>' line",), self.name)
        expected = str(spec.get("expected", "")).strip()
        if not expected:
            return VerificationOutcome(False, 0.0, ans, ("Spec has no non-empty 'expected' token; cannot verify",), self.name)
        if ans.strip().lower() == expected.lower():
            return VerificationOutcome(True, 1.0, ans, (), self.name)
        diags.append(f"Logic conclusion {ans!r} violates required deduction")
        return VerificationOutcome(False, 0.15, ans, tuple(diags), self.name)


class CalibratedAbstentionGate:
    """Platt-calibrated confidence & OOD abstention gate fitted strictly on calibration data."""

    def __init__(self, threshold: float = 0.55) -> None:
        self.a: float = 1.0
        self.b: float = 0.0
        self.threshold: float = float(threshold)
        self.fitted: bool = False

    @staticmethod
    def _logit(c: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(c, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        return np.log(clipped / (1.0 - clipped))

    def fit(
        self,
        raw_confidences: Sequence[float],
        is_correct: Sequence[bool],
        *,
        ood_confidences: Sequence[float] = (),
        max_ood_accept_rate: float = 0.10,
        iters: int = 500,
        lr: float = 0.1,
    ) -> Dict[str, Any]:
        if len(raw_confidences) < 4 or len(raw_confidences) != len(is_correct):
            raise ValueError("Calibration requires >= 4 aligned (confidence, correct) records")
        x = self._logit(np.asarray(raw_confidences, dtype=np.float64))
        y = np.asarray(is_correct, dtype=np.float64)
        a, b = 1.0, 0.0
        for _ in range(iters):
            p = 1.0 / (1.0 + np.exp(-(a * x + b)))
            a -= lr * float(np.mean((p - y) * x))
            b -= lr * float(np.mean(p - y))
        self.a, self.b = float(a), float(b)
        self.fitted = True

        if ood_confidences:
            ood_cal = sorted(self.calibrate(c) for c in ood_confidences)
            idx = min(len(ood_cal) - 1, int(math.floor((1.0 - max_ood_accept_rate) * len(ood_cal))))
            self.threshold = max(self.threshold, min(0.99, ood_cal[idx] + 1e-3))

        return {"a": round(self.a, 4), "b": round(self.b, 4), "threshold": round(self.threshold, 4)}

    def calibrate(self, raw_conf: float) -> float:
        x = float(self._logit(np.array([raw_conf]))[0])
        z = max(-30.0, min(30.0, self.a * x + self.b))
        return float(1.0 / (1.0 + math.exp(-z)))

    def should_abstain(self, raw_conf: float, *, verified: bool) -> Tuple[bool, float]:
        cal = self.calibrate(raw_conf)
        if verified:
            return False, max(cal, self.threshold)
        return cal < self.threshold, cal


class V11ReasoningEngine:
    """Retention-aware reasoning engine with adaptive sampling & monotone self-correction."""

    def __init__(
        self,
        generator: Callable[[str, float, int], str],
        *,
        verifiers: Optional[Mapping[str, IndependentVerifier]] = None,
        calibrator: Optional[CalibratedAbstentionGate] = None,
        config: Optional[ReasoningConfig] = None,
    ) -> None:
        self.generator = generator
        self.verifiers: Dict[str, IndependentVerifier] = dict(
            verifiers
            or {
                "exact_math": ExactMathVerifier(),
                "financial_invariant": FinancialInvariantVerifier(),
                "logic_and_constraint": LogicAndConstraintVerifier(),
            }
        )
        self.config = config or ReasoningConfig()
        self.calibrator = calibrator or CalibratedAbstentionGate(threshold=self.config.abstention_threshold)

    @classmethod
    def from_native_model(
        cls,
        model: Any,
        tokenizer: Any,
        *,
        max_new_tokens: int = 64,
        config: Optional[ReasoningConfig] = None,
        calibrator: Optional[CalibratedAbstentionGate] = None,
    ) -> "V11ReasoningEngine":
        def _gen(prompt: str, temperature: float, seed_offset: int) -> str:
            import torch

            torch.manual_seed(20261215 + seed_offset)
            res = model.generate(tokenizer, prompt, max_new_tokens=max_new_tokens, temperature=temperature)
            return str(res["generated_text"])

        return cls(_gen, config=config, calibrator=calibrator)

    @staticmethod
    def decompose_prompt(prompt: str) -> List[str]:
        clauses = [c.strip() for c in re.split(r"(?<=[.?;])\s+", prompt.strip()) if c.strip()]
        return clauses if len(clauses) > 1 else [prompt.strip()]

    @staticmethod
    def _safe_verify(verifier: IndependentVerifier, prompt: str, text: str, spec: Mapping[str, Any]) -> VerificationOutcome:
        try:
            out = verifier.verify(prompt, text, spec)
        except Exception as exc:  # fail closed: a crashing verifier never verifies
            return VerificationOutcome(False, 0.0, None, (f"Verifier error: {type(exc).__name__}",), getattr(verifier, "name", "unknown"))
        if out.verified and out.score < 0.5:
            return VerificationOutcome(False, out.score, out.extracted_answer, out.diagnostics + ("Inconsistent verified/score",), out.verifier_name)
        return out

    def _select_verifier(self, spec: Mapping[str, Any]) -> IndependentVerifier:
        vname = str(spec.get("verifier", "exact_math"))
        if vname not in self.verifiers:
            raise ValueError(f"Unknown verifier: {vname!r}")
        return self.verifiers[vname]

    def solve(
        self,
        prompt: str,
        *,
        verification_spec: Optional[Mapping[str, Any]] = None,
        effort: Optional[str] = None,
    ) -> ReasoningTrace:
        if not prompt or len(prompt) > self.config.max_prompt_chars:
            raise ValueError("Prompt empty or exceeds max_prompt_chars")
        eff = effort or self.config.effort
        if eff not in EFFORT_BUDGETS:
            raise ValueError(f"Unknown reasoning effort: {eff!r}")
        budget = EFFORT_BUDGETS[eff]
        spec = dict(verification_spec or {"verifier": "exact_math"})
        verifier = self._select_verifier(spec)
        subproblems = self.decompose_prompt(prompt) if budget["decompose"] else [prompt]

        candidates: List[Tuple[str, VerificationOutcome]] = []
        extracted_answers: List[Optional[str]] = []
        for idx in range(budget["max_samples"]):
            temp = 0.0 if idx == 0 else 0.6
            text = self.generator(prompt, temp, idx)
            outcome = self._safe_verify(verifier, prompt, text, spec)
            candidates.append((text, outcome))
            extracted_answers.append(outcome.extracted_answer)

            if outcome.verified and idx + 1 >= budget["min_samples"]:
                break
            if idx + 1 >= budget["min_samples"]:
                _, k, n = plurality_vote(extracted_answers)
                if k > 0 and beta_posterior_gt_half(k, n) >= budget["tau"]:
                    break

        plurality_ans, agree_k, n_samples = plurality_vote(extracted_answers)
        best_text, best_outcome = max(
            candidates,
            key=lambda pair: (
                1 if pair[1].verified else 0,
                pair[1].score,
                1 if canonicalize_answer(pair[1].extracted_answer) == canonicalize_answer(plurality_ans) else 0,
            ),
        )
        initial_text, initial_outcome = best_text, best_outcome
        preserved_verified = bool(initial_outcome.verified)

        round_log: List[Dict[str, Any]] = []
        accepted_rev = 0
        rejected_rev = 0
        rounds_used = 0

        if not best_outcome.verified:
            for r in range(budget["max_correct_rounds"]):
                rounds_used += 1
                diag_block = "; ".join(best_outcome.diagnostics) or "Independent verification failed"
                critique_prompt = (
                    f"{prompt}\n\n"
                    f"Previous attempt:\n{best_text}\n\n"
                    f"Independent verifier diagnostics: {diag_block}\n"
                    f"Fix the specific error above and conclude with a corrected 'ANSWER: <value>' line."
                )
                revised_text = self.generator(critique_prompt, 0.0, 100 + r)
                revised_outcome = self._safe_verify(verifier, prompt, revised_text, spec)
                strictly_better = (
                    (revised_outcome.verified and not best_outcome.verified)
                    or (revised_outcome.score > best_outcome.score + 1e-9)
                )
                round_log.append(
                    {
                        "round": r + 1,
                        "diagnostics_sent": diag_block,
                        "prev_score": best_outcome.score,
                        "new_score": revised_outcome.score,
                        "new_verified": revised_outcome.verified,
                        "accepted": strictly_better,
                    }
                )
                if strictly_better:
                    best_text, best_outcome = revised_text, revised_outcome
                    accepted_rev += 1
                    if best_outcome.verified:
                        break
                else:
                    rejected_rev += 1

        posterior_conf = (agree_k + 1.0) / (n_samples + 2.0)
        raw_conf = 0.5 * posterior_conf + 0.5 * best_outcome.score
        abstained, cal_conf = self.calibrator.should_abstain(raw_conf, verified=best_outcome.verified)
        if self.config.require_verification_for_accept and not best_outcome.verified:
            abstained = True

        return ReasoningTrace(
            prompt=prompt,
            effort=eff,
            subproblems=subproblems,
            initial_draft=initial_text,
            initial_verification=initial_outcome,
            final_response="ABSTAIN" if abstained else best_text,
            final_answer=None if abstained else best_outcome.extracted_answer,
            final_verification=best_outcome,
            abstained=abstained,
            calibrated_confidence=round(cal_conf, 4),
            samples_used=len(candidates),
            correction_rounds_used=rounds_used,
            accepted_revisions=accepted_rev,
            rejected_revisions=rejected_rev,
            preserved_verified_initial=preserved_verified,
            round_log=round_log,
        )
