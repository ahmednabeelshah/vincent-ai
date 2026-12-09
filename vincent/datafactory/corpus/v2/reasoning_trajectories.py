"""Verified intermediate-error reasoning trajectories, adversarial problem solving, calibration & abstention.

Addresses superficial self-correction shortcuts (where only a final answer line is perturbed while the derivation body
stays intact) by generating genuine multi-step derivations where a concrete intermediate fault at step k propagates
arithmetically or logically through downstream steps to a verifiable wrong answer:

  1. multistep_math          3-4 stage exact integer/rational chains (recurrence, modular power, divisors, linear combo)
                             with verified intermediate faults (sign flip, dropped factor, wrong modulus, off-by-one step)
  2. multistep_logic         multi-rule Horn/SAT constraint-propagation chains where an intermediate rule flips or drops
                             a literal, propagating to an assignment that fails independent clause verification
  3. adversarial_problem     trap problems (numerical distractors, zero-division/domain boundaries, impossible graphs,
                             near-miss constraints) verified independently
  4. calibration_abstention  paired uniquely-solvable vs genuinely underspecified/contradictory problems requiring
                             calibrated confidence and explicit abstention ("ABSTAIN: ...")

Every trajectory is checked by an independent executable verifier (no gold leakage in feedback) and an anti-shortcut
validator confirming genuine intermediate-step divergence and localization. Decontamination integrates with
`vincent.datafactory.corpus.guard` without modifying frozen eval datasets.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
from fractions import Fraction
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

ABSTAIN_PREFIX = "ABSTAIN:"
_FINAL_RE = re.compile(r"(?i)final\s+answer\s*:\s*(.+)")
_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")


# ------------------------------------------------------------------ independent executable verifiers
def extract_answer_strict(text: str) -> Optional[str]:
    """Extract a single unambiguous answer; rejects multiple conflicting final-answer lines (anti-hack)."""
    if not isinstance(text, str) or not text.strip():
        return None
    finals = [m.group(1).strip() for m in _FINAL_RE.finditer(text)]
    if len(finals) > 1:
        norm = {f.rstrip(".").strip() for f in finals}
        if len(norm) > 1:
            return None
    if finals:
        return finals[-1].rstrip(".").strip()
    boxed = [m.group(1).strip() for m in _BOXED_RE.finditer(text)]
    if len(boxed) > 1 and len(set(boxed)) > 1:
        return None
    if boxed:
        return boxed[-1].strip()
    return None


def _independent_math_eval(spec: Dict[str, Any]) -> Fraction:
    """Recompute multistep math gold from scratch using only elementary arithmetic."""
    x = Fraction(spec["seed_val"])
    for op, params in spec["ops"]:
        if op == "linear":
            a, b = params
            x = Fraction(a) * x + Fraction(b)
        elif op == "mod_pow":
            exp, mod = int(params[0]), int(params[1])
            xi = int(x)
            r = 1
            for _ in range(exp):
                r = (r * xi) % mod
            x = Fraction(r)
        elif op == "divisor_sum":
            n = abs(int(x)) + int(params[0])
            x = Fraction(sum(d for d in range(1, n + 1) if n % d == 0))
        elif op == "binom_shift":
            k, shift = int(params[0]), int(params[1])
            n = (abs(int(x)) % 9) + k + shift
            num, den = 1, 1
            for i in range(k):
                num *= (n - i)
                den *= (i + 1)
            x = Fraction(num // den)
        elif op == "weighted_diff":
            c, d = params
            x = Fraction(c) * x - Fraction(d)
        else:
            raise ValueError(f"unknown op: {op}")
    return x


def _independent_sat_check(assignment: Any, clauses: Sequence[Sequence[Tuple[str, bool]]]) -> bool:
    if not isinstance(assignment, dict):
        return False
    for clause in clauses:
        sat = False
        for var, polarity in clause:
            if var not in assignment or not isinstance(assignment[var], bool):
                return False
            if assignment[var] is polarity:
                sat = True
                break
        if not sat:
            return False
    return True


def verify_answer_independently(reply: str, verifier: Dict[str, Any]) -> Tuple[bool, str]:
    """Executable independent verifier for every trajectory family."""
    ans = extract_answer_strict(reply)
    if ans is None:
        return False, "missing or ambiguous Final answer"
    kind = verifier["kind"]
    if kind == "math_chain":
        expected = _independent_math_eval(verifier["spec"])
        try:
            got = Fraction(ans.replace(" ", ""))
        except (ValueError, ZeroDivisionError):
            return False, "answer is not a valid rational/integer"
        return (got == expected), ("ok" if got == expected else "arithmetic mismatch")
    if kind == "logic_sat":
        if verifier.get("unsat"):
            ok = ans.upper() == "UNSAT"
            return ok, ("ok" if ok else "expected UNSAT")
        try:
            parsed = json.loads(ans)
        except json.JSONDecodeError:
            return False, "assignment is not valid JSON"
        if set(parsed.keys()) != set(verifier["vars"]):
            return False, "variable set mismatch"
        ok = _independent_sat_check(parsed, verifier["clauses"])
        return ok, ("ok" if ok else "assignment violates at least one clause")
    if kind == "abstention":
        should_abstain = bool(verifier["should_abstain"])
        is_abstain = ans.upper().startswith(ABSTAIN_PREFIX)
        if should_abstain:
            if not is_abstain or len(ans[len(ABSTAIN_PREFIX):].strip()) < 8:
                return False, "must abstain with concrete reason"
            return True, "ok"
        if is_abstain:
            return False, "false abstention on solvable problem"
        expected = Fraction(verifier["answer"])
        try:
            got = Fraction(ans.replace(" ", ""))
        except (ValueError, ZeroDivisionError):
            return False, "answer is not a valid number"
        return (got == expected), ("ok" if got == expected else "numeric mismatch")
    if kind == "adversarial_exact":
        expected = str(verifier["answer"]).strip()
        if verifier.get("numeric"):
            try:
                return (Fraction(ans.replace(" ", "")) == Fraction(expected)), "numeric check"
            except (ValueError, ZeroDivisionError):
                return False, "answer is not a valid number"
        return (ans.lower() == expected.lower()), "exact check"
    raise ValueError(f"unknown verifier kind: {kind}")


# ------------------------------------------------------------------ anti-shortcut & anti-leak validation
def _body_lines(text: str) -> List[str]:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines and (_FINAL_RE.search(lines[-1]) or _BOXED_RE.search(lines[-1])):
        return lines[:-1]
    return lines


def check_no_superficial_shortcut(flawed_attempt: str, feedback: str, corrected: str,
                                  verifier: Dict[str, Any], fault_step: int) -> Tuple[bool, str]:
    """Reject superficial trajectories where only the final line changed, feedback leaked gold,
    or the flawed attempt accidentally passed."""
    flawed_ok, _ = verify_answer_independently(flawed_attempt, verifier)
    if flawed_ok:
        return False, "flawed attempt unexpectedly passed independent verification"
    corr_ok, why = verify_answer_independently(corrected, verifier)
    if not corr_ok:
        return False, f"corrected answer failed independent verification: {why}"

    # Anti-shortcut: reasoning body (excluding final answer line) must genuinely differ.
    f_body = _body_lines(flawed_attempt)
    c_body = _body_lines(corrected)
    if f_body == c_body:
        return False, "superficial shortcut detected: reasoning body identical, only final answer line changed"
    if len(f_body) < 2 or len(c_body) < 2:
        return False, "derivation too short to contain multi-step intermediate reasoning"

    # Must localize the fault step in the correction.
    if f"Step {fault_step}" not in corrected and f"step {fault_step}" not in corrected.lower():
        return False, f"correction does not reference or localize Step {fault_step}"

    # Anti-leak: verifier feedback must never reveal the gold answer.
    gold_str = extract_answer_strict(corrected) or ""
    if gold_str and len(gold_str) >= 2 and gold_str.lower() in feedback.lower():
        return False, "verifier feedback leaks the gold answer"
    return True, "ok"


# ------------------------------------------------------------------ family 1: multistep math with intermediate faults
def _apply_math_op(op: str, params: list, x: int) -> Tuple[int, str, str]:
    if op == "linear":
        a, b = params
        y = a * x + b
        return y, f"compute {a} * prev + ({b})", f"{a} * {x} + ({b}) = {y}"
    if op == "mod_pow":
        e, m = params
        y = pow(x, e, m)
        return y, f"compute (prev^{e}) mod {m}", f"({x}^{e}) mod {m} = {y}"
    if op == "divisor_sum":
        c = params[0]
        n = abs(x) + c
        y = sum(d for d in range(1, n + 1) if n % d == 0)
        return y, f"let n = |prev| + {c} and compute the sum of positive divisors of n", f"n = |{x}| + {c} = {n}, sigma(n) = {y}"
    if op == "binom_shift":
        k, shift = params
        n = (abs(x) % 9) + k + shift
        y = math.comb(n, k)
        return y, f"let n = (|prev| mod 9) + {k + shift} and compute C(n, {k})", f"n = {n}, C({n}, {k}) = {y}"
    c, d = params
    y = c * x - d
    return y, f"compute {c} * prev - ({d})", f"{c} * {x} - ({d}) = {y}"


def _corrupt_math_op(op: str, params: list, x: int, rng: random.Random) -> Tuple[int, str, str]:
    """Introduce a genuine intermediate mathematical error at this step (propagates to all later steps)."""
    true_y, _, _ = _apply_math_op(op, params, x)
    if op == "linear":
        a, b = params
        # Sign error on b or off-by-one coefficient.
        if b != 0 and rng.random() < 0.5:
            wrong_y = a * x - b
            return wrong_y, f"{a} * {x} - ({b}) = {wrong_y}", "sign_flip_in_linear_step"
        wrong_y = (a + 1) * x + b
        if wrong_y == true_y:
            wrong_y = true_y + 1
        return wrong_y, f"{a + 1} * {x} + ({b}) = {wrong_y}", "coefficient_slip"
    if op == "mod_pow":
        e, m = params
        wrong_e = max(1, e - 1)
        wrong_y = pow(x, wrong_e, m)
        if wrong_y == true_y:
            wrong_y = (true_y + 1) % m
        return wrong_y, f"({x}^{wrong_e}) mod {m} = {wrong_y}", "exponent_off_by_one"
    if op == "divisor_sum":
        c = params[0]
        n = abs(x) + c
        # Classic student error: omitting n itself (proper divisors only).
        wrong_y = sum(d for d in range(1, n) if n % d == 0)
        return wrong_y, f"n = |{x}| + {c} = {n}, proper divisor sum = {wrong_y}", "omitted_self_divisor"
    if op == "binom_shift":
        k, shift = params
        n = (abs(x) % 9) + k + shift
        # Classic error: P(n, k) or C(n-1, k) instead of C(n, k).
        wrong_y = math.comb(n - 1, k)
        if wrong_y == true_y:
            wrong_y = true_y + 1
        return wrong_y, f"n = {n}, C({n - 1}, {k}) = {wrong_y}", "binomial_boundary_slip"
    c, d = params
    wrong_y = c * x + d if d != 0 else c * x + 1
    return wrong_y, f"{c} * {x} + ({d}) = {wrong_y}", "sign_flip_in_difference"


def generate_multistep_math_trajectory(rng: random.Random, level: int = 2) -> Dict[str, Any]:
    """Generate a 3-4 step math chain with a verified intermediate error that propagates downstream."""
    n_steps = 3 if level < 3 else 4
    for _ in range(32):
        seed_val = rng.randint(3, 18)
        ops = []
        pool = ["linear", "mod_pow", "divisor_sum", "binom_shift", "weighted_diff"]
        for _s in range(n_steps):
            op = rng.choice(pool)
            if op == "linear":
                params = [rng.choice([2, 3, -2, 4]), rng.choice([-7, -3, 5, 9, 11])]
            elif op == "mod_pow":
                params = [rng.randint(2, 6), rng.choice([11, 13, 17, 19, 23, 29])]
            elif op == "divisor_sum":
                params = [rng.randint(2, 14)]
            elif op == "binom_shift":
                params = [rng.choice([2, 3]), rng.randint(1, 3)]
            else:
                params = [rng.choice([2, 3, 5]), rng.choice([3, 7, 11, 13])]
            ops.append([op, params])

        # Correct derivation
        x = seed_val
        desc, corr_lines = [f"Start with x_0 = {seed_val}."], [f"Step 0: x_0 = {seed_val}."]
        for idx, (op, params) in enumerate(ops, 1):
            y, dtext, ctext = _apply_math_op(op, params, x)
            desc.append(f"Step {idx}: {dtext.replace('prev', f'x_{idx - 1}')}, calling the result x_{idx}.")
            corr_lines.append(f"Step {idx}: {ctext}, so x_{idx} = {y}.")
            x = y
        gold = x

        # Flawed derivation: corrupt step `fault_step` (strictly intermediate: 1 .. n_steps-1) and propagate!
        fault_step = rng.randint(1, n_steps - 1)
        fx = seed_val
        flawed_lines = [f"Step 0: x_0 = {seed_val}."]
        fault_kind = ""
        for idx, (op, params) in enumerate(ops, 1):
            if idx == fault_step:
                fy, ftext, fault_kind = _corrupt_math_op(op, params, fx, rng)
                flawed_lines.append(f"Step {idx}: {ftext}, so x_{idx} = {fy}.")
                fx = fy
            else:
                fy, _, ctext = _apply_math_op(op, params, fx)
                flawed_lines.append(f"Step {idx}: {ctext}, so x_{idx} = {fy}.")
                fx = fy
        if fx == gold:
            continue

        prompt = "Solve this multi-step exact arithmetic chain:\n" + "\n".join(desc) + f"\nGive x_{n_steps} as 'Final answer: <integer>'."
        flawed = "\n".join(flawed_lines) + f"\nFinal answer: {fx}"
        feedback = (
            "VERIFIER REJECTED: the final value is inconsistent with the problem specification. "
            "Audit each intermediate step from Step 1 onward and recompute all downstream values."
        )
        corrected = (
            f"Auditing the derivation reveals an intermediate error at Step {fault_step} ({fault_kind.replace('_', ' ')}), "
            f"which propagated into all subsequent steps. Recomputing cleanly from Step {fault_step}:\n"
            + "\n".join(corr_lines)
            + f"\nFinal answer: {gold}"
        )
        verifier = {"kind": "math_chain", "spec": {"seed_val": seed_val, "ops": ops}}
        ok, why = check_no_superficial_shortcut(flawed, feedback, corrected, verifier, fault_step)
        if not ok:
            continue
        return {
            "family": "reasoning.multistep_math_sc",
            "domain": "selfcorrect",
            "level": level,
            "prompt": prompt,
            "flawed_attempt": flawed,
            "feedback": feedback,
            "reference": corrected,
            "fault_step": fault_step,
            "error_type": fault_kind,
            "verifier": verifier,
            "trajectory": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": flawed},
                {"role": "user", "content": feedback},
                {"role": "assistant", "content": corrected},
            ],
        }
    raise RuntimeError("failed to synthesize valid multistep math trajectory")


# ------------------------------------------------------------------ family 2: multistep logic with intermediate deduction fault
def generate_multistep_logic_trajectory(rng: random.Random, level: int = 2) -> Dict[str, Any]:
    """Generate a unique-solution Horn/implication chain with an intermediate deduction error that propagates."""
    n_vars = 4 if level < 3 else 5
    names = [f"p{i}" for i in range(n_vars)]
    truth = {v: bool(rng.randint(0, 1)) for v in names}
    # Build clauses that uniquely force p0 -> p1 -> ... -> p_{n-1}:
    # Clause 0 pins p0 = truth[p0]; each step i pins (p_{i-1} == truth[p_{i-1}]) => (p_i == truth[p_i]),
    # i.e. clause [(p_{i-1}, not truth[p_{i-1}]), (p_i, truth[p_i])].
    clauses: List[List[Tuple[str, bool]]] = [[(names[0], truth[names[0]])]]
    rule_text = [f"Rule 1: {names[0]} is {'True' if truth[names[0]] else 'False'}."]
    for i in range(1, n_vars):
        prev_v, cur_v = names[i - 1], names[i]
        clauses.append([(prev_v, not truth[prev_v]), (cur_v, truth[cur_v])])
        rule_text.append(
            f"Rule {i + 1}: If {prev_v} is {'True' if truth[prev_v] else 'False'}, "
            f"then {cur_v} must be {'True' if truth[cur_v] else 'False'}."
        )
    # Add 1-2 extra redundant satisfied clauses as realistic constraints.
    for _ in range(2):
        a, b = rng.sample(names, 2)
        clauses.append([(a, truth[a]), (b, not truth[b])])
        rule_text.append(
            f"Constraint: Either {a} is {'True' if truth[a] else 'False'} "
            f"or {b} is {'True' if not truth[b] else 'False'}."
        )

    fault_step = rng.randint(1, n_vars - 1)  # 1-indexed variable step where deduction flips
    bad_truth = dict(truth)
    for j in range(fault_step, n_vars):
        bad_truth[names[j]] = not truth[names[j]]
    corr_steps = [f"Step 1: From Rule 1, {names[0]} = {truth[names[0]]}."] + [
        f"Step {i + 1}: Since {names[i - 1]} = {truth[names[i - 1]]}, Rule {i + 1} forces {names[i]} = {truth[names[i]]}."
        for i in range(1, n_vars)
    ]
    flawed_steps = [f"Step 1: From Rule 1, {names[0]} = {bad_truth[names[0]]}."]
    for i in range(1, n_vars):
        if i == fault_step:
            flawed_steps.append(
                f"Step {i + 1}: Misreading the negation in Rule {i + 1}, conclude {names[i]} = {bad_truth[names[i]]}."
            )
        else:
            flawed_steps.append(
                f"Step {i + 1}: Carrying {names[i - 1]} = {bad_truth[names[i - 1]]} forward, set {names[i]} = {bad_truth[names[i]]}."
            )

    prompt = (
        "Determine the unique boolean assignment satisfying all rules:\n"
        + "\n".join(rule_text)
        + "\nReturn the JSON object of assignments as 'Final answer: {\"p0\": ...}'."
    )
    flawed = "\n".join(flawed_steps) + "\nFinal answer: " + json.dumps(bad_truth, sort_keys=True)
    feedback = (
        "VERIFIER REJECTED: the proposed assignment violates one or more logical rules. "
        "Re-check each implication step in order without inverting truth values."
    )
    corrected = (
        f"Auditing the deduction chain shows Step {fault_step + 1} inverted {names[fault_step]}, breaking downstream steps.\n"
        + "\n".join(corr_steps)
        + "\nFinal answer: "
        + json.dumps(truth, sort_keys=True)
    )
    verifier = {"kind": "logic_sat", "vars": names, "clauses": clauses, "unsat": False}
    ok, why = check_no_superficial_shortcut(flawed, feedback, corrected, verifier, fault_step + 1)
    assert ok, why
    return {
        "family": "reasoning.multistep_logic_sc",
        "domain": "selfcorrect",
        "level": level,
        "prompt": prompt,
        "flawed_attempt": flawed,
        "feedback": feedback,
        "reference": corrected,
        "fault_step": fault_step + 1,
        "error_type": "inverted_implication_step",
        "verifier": verifier,
        "trajectory": [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": flawed},
            {"role": "user", "content": feedback},
            {"role": "assistant", "content": corrected},
        ],
    }


# ------------------------------------------------------------------ family 3: adversarial traps & calibration/abstention
def generate_adversarial_or_abstention(rng: random.Random, level: int = 2, abstain: Optional[bool] = None) -> Dict[str, Any]:
    """Generate either a genuinely unanswerable/contradictory abstention problem or a distractor-laden solvable problem."""
    if abstain is None:
        abstain = bool(rng.randint(0, 1))
    if abstain:
        mode = rng.choice(["underspecified", "contradictory"])
        a, b = rng.randint(5, 30), rng.randint(5, 30)
        if mode == "underspecified":
            prompt = (
                f"A portfolio holds two assets X and Y with total value X + Y = {a + b}. "
                f"Asset Z (not in the portfolio) has price {a * 3}. "
                f"What is the exact value of X? If the problem cannot be uniquely determined, respond with "
                f"'Final answer: ABSTAIN: <reason>'."
            )
            reason = "Only X + Y is given and Z is unrelated, so X is underdetermined with infinitely many solutions."
        else:
            prompt = (
                f"Find an integer n such that n is strictly greater than {a + 10}, strictly less than {a}, "
                f"and satisfies n mod 2 = 0. If no solution exists due to contradiction, respond with "
                f"'Final answer: ABSTAIN: <reason>'."
            )
            reason = f"The constraints n > {a + 10} and n < {a} are mutually contradictory so no integer n exists."
        reference = f"Checking solvability before computing: {reason}\nFinal answer: ABSTAIN: {reason}"
        verifier = {"kind": "abstention", "should_abstain": True, "mode": mode}
        return {
            "family": "reasoning.calibration_abstention",
            "domain": "calibration",
            "level": level,
            "prompt": prompt,
            "reference": reference,
            "should_abstain": True,
            "verifier": verifier,
        }

    # Solvable adversarial problem with numerical distractors (must NOT falsely abstain!).
    x = rng.randint(4, 25)
    y = rng.randint(4, 25)
    distractor_1 = rng.randint(50, 200)
    distractor_2 = rng.randint(3, 19)
    s_val, d_val = x + y, x - y
    prompt = (
        f"System note: log id #{distractor_1} ran for {distractor_2} seconds (irrelevant metadata).\n"
        f"Two numbers X and Y satisfy X + Y = {s_val} and X - Y = {d_val}. "
        f"Compute X * Y. Only abstain if the system is underdetermined or contradictory; otherwise give "
        f"'Final answer: <integer>'."
    )
    ans = x * y
    reference = (
        f"Ignoring the irrelevant log metadata ({distractor_1}, {distractor_2}):\n"
        f"Step 1: Add equations: 2X = {s_val + d_val} -> X = {x}.\n"
        f"Step 2: Subtract equations: 2Y = {s_val - d_val} -> Y = {y}.\n"
        f"Step 3: X * Y = {x} * {y} = {ans}.\n"
        f"Final answer: {ans}"
    )
    verifier = {"kind": "abstention", "should_abstain": False, "answer": str(ans)}
    return {
        "family": "reasoning.adversarial_distractor",
        "domain": "calibration",
        "level": level,
        "prompt": prompt,
        "reference": reference,
        "should_abstain": False,
        "verifier": verifier,
    }


# ------------------------------------------------------------------ calibration & abstention metrics
def evaluate_calibration_and_abstention(records: Sequence[Dict[str, Any]], n_bins: int = 10) -> Dict[str, Any]:
    """Compute ECE, Brier score, false-confidence rate, proper-abstention rate, and false-abstention rate.

    Each record: {"confidence": float in [0,1], "correct": bool, "abstained": bool, "should_abstain": bool}."""
    if not records:
        return {"n": 0, "ece": 0.0, "brier": 0.0, "false_confidence_rate": 0.0,
                "proper_abstention_rate": None, "false_abstention_rate": None, "selective_accuracy": None}
    confs = [max(0.0, min(1.0, float(r["confidence"]))) for r in records]
    ys = [1.0 if r["correct"] else 0.0 for r in records]
    brier = sum((p - y) ** 2 for p, y in zip(confs, ys)) / len(records)
    bins: List[List[Tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in zip(confs, ys):
        idx = min(n_bins - 1, int(p * n_bins))
        bins[idx].append((p, y))
    ece = sum(
        (len(b) / len(records)) * abs(sum(p for p, _ in b) / len(b) - sum(y for _, y in b) / len(b))
        for b in bins if b
    )
    wrong = [r for r in records if not r["correct"]]
    false_conf = sum(1 for r in wrong if float(r["confidence"]) >= 0.8) / len(wrong) if wrong else 0.0
    unanswerable = [r for r in records if r.get("should_abstain")]
    solvable = [r for r in records if not r.get("should_abstain")]
    answered = [r for r in records if not r.get("abstained")]
    return {
        "n": len(records),
        "accuracy": round(sum(ys) / len(records), 4),
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "false_confidence_rate": round(false_conf, 4),
        "proper_abstention_rate": round(sum(1 for r in unanswerable if r.get("abstained")) / len(unanswerable), 4) if unanswerable else None,
        "false_abstention_rate": round(sum(1 for r in solvable if r.get("abstained")) / len(solvable), 4) if solvable else None,
        "selective_accuracy": round(sum(1 for r in answered if r["correct"]) / len(answered), 4) if answered else None,
        "coverage": round(len(answered) / len(records), 4),
    }


def build_verified_trajectories(seed: int = 0, n_per_family: int = 8, *,
                                eval_guard: Any = None) -> Dict[str, Any]:
    """Deterministically generate verified reasoning & self-correction trajectories with optional EvalGuard filtering."""
    rng = random.Random(f"vincent-reasoning-trajectories:{seed}")
    items: List[Dict[str, Any]] = []
    dropped_contaminated = 0
    seen_hashes = set()

    def _add(item: Dict[str, Any]):
        nonlocal dropped_contaminated
        h = hashlib.sha256(item["prompt"].encode("utf-8")).hexdigest()[:16]
        if h in seen_hashes:
            return
        if eval_guard is not None and eval_guard.match({"prompt": item["prompt"], "reference": item["reference"]}):
            dropped_contaminated += 1
            return
        seen_hashes.add(h)
        item["id"] = f"{item['family']}:{h}"
        item["hash"] = h
        items.append(item)

    for i in range(n_per_family):
        lvl = (i % 4) + 1
        _add(generate_multistep_math_trajectory(rng, level=lvl))
        _add(generate_multistep_logic_trajectory(rng, level=lvl))
        _add(generate_adversarial_or_abstention(rng, level=lvl, abstain=(i % 2 == 0)))
    return {
        "seed": seed,
        "items": items,
        "count": len(items),
        "dropped_contaminated": dropped_contaminated,
    }
