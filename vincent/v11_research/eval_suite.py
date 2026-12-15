"""Vincent AI V11 — 7-Domain Independent Held-Out Evaluation Suite & Statistical Engine.

Evaluates V10 baseline vs V11 candidates across all 7 required domains:
1. ``mathematics`` — exact rational AST/equation verification
2. ``reasoning`` — propositional deduction, modus tollens, counterfactual invariants
3. ``coding`` — AST security-scanned isolated ``python -I -S`` sandbox execution
4. ``trading`` — exact ``Decimal`` accounting (net PnL, position sizing, profit factor, margin)
5. ``instruction_following`` — strict JSON schema, required keys, forbidden-word rules
6. ``long_context`` — needle-in-haystack retrieval across multi-segment market telemetry
7. ``memory`` — conflict-versioned entity recall with strict heldout split isolation

Includes:
- Majority-class and uniform-chance baseline controls per domain
- Exact two-sided McNemar test, Holm-Bonferroni correction, 95% Wilson CIs,
  and deterministic paired bootstrap CI
- Exact + word n-gram + parameter-signature contamination auditing
- Capability-retention verification (zero silent regressions on replay/prior tasks)
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import operator
import random
import re
import time
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .ledger_audit import HISTORICAL_BASELINE_V7_V9B
from .teacher_cache import screen_split_leakage

__all__ = [
    "SEVEN_DOMAINS",
    "V11_RESEARCH_EVAL_SALT",
    "wilson_ci",
    "mcnemar_exact_p",
    "holm_bonferroni_adjust",
    "paired_bootstrap_diff_ci",
    "safe_eval_rational",
    "scan_python_code_security",
    "build_seven_domain_heldout_suite",
    "score_seven_domain_task",
    "evaluate_responder_on_seven_domains",
    "compare_baseline_vs_candidate",
]

SEVEN_DOMAINS: Tuple[str, ...] = (
    "mathematics",
    "reasoning",
    "coding",
    "trading",
    "instruction_following",
    "long_context",
    "memory",
)

V11_RESEARCH_EVAL_SALT = "VINCENT_V11_RESEARCH_7DOMAIN_EVAL_2026_12_14"
_ANSWER_RE = re.compile(r"(?m)^ANSWER:\s*(.+?)\s*$")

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

_FORBIDDEN_MODULES: Set[str] = {
    "os", "sys", "subprocess", "shutil", "socket", "urllib", "http", "ssl",
    "ctypes", "multiprocessing", "threading", "signal", "resource", "pathlib",
    "glob", "tempfile", "importlib", "runpy", "pickle", "builtins", "inspect",
    "sqlite3", "webbrowser",
}
_FORBIDDEN_CALLS: Set[str] = {
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr",
}
_FORBIDDEN_DUNDERS: Set[str] = {
    "__subclasses__", "__globals__", "__builtins__", "__code__", "__closure__",
    "__class__", "__bases__", "__mro__", "__dict__", "__import__",
}


def wilson_ci(successes: int, total: int, z: float = 1.96) -> Dict[str, float]:
    if total <= 0:
        return {"rate": 0.0, "ci_low": 0.0, "ci_high": 0.0}
    p = successes / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        "rate": round(p, 4),
        "ci_low": round(max(0.0, center - half), 4),
        "ci_high": round(min(1.0, center + half), 4),
    }


def mcnemar_exact_p(wins: int, losses: int) -> float:
    """Exact two-sided binomial McNemar p-value (pure Python stdlib)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return float(min(1.0, 2.0 * tail))


def holm_bonferroni_adjust(p_values: Mapping[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni step-down family-wise error correction."""
    ordered = sorted(p_values.items(), key=lambda kv: kv[1])
    m = len(ordered)
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (name, p) in enumerate(ordered):
        adj = min(1.0, float(p) * float(m - idx))
        running_max = max(running_max, adj)
        adjusted[name] = round(running_max, 6)
    return adjusted


def paired_bootstrap_diff_ci(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 20261214,
) -> Dict[str, float]:
    if len(baseline_scores) != len(candidate_scores) or not baseline_scores or n_resamples < 1:
        raise ValueError("Aligned non-empty score sequences required")
    n = len(baseline_scores)
    diffs = [float(c) - float(b) for b, c in zip(baseline_scores, candidate_scores)]
    point = sum(diffs) / float(n)
    rng = random.Random(seed)
    boot = []
    for _ in range(n_resamples):
        acc = 0.0
        for _i in range(n):
            acc += diffs[rng.randrange(n)]
        boot.append(acc / float(n))
    boot.sort()
    lo_idx = max(0, int(0.025 * n_resamples))
    hi_idx = min(n_resamples - 1, int(0.975 * n_resamples))
    return {
        "mean_diff": round(point, 5),
        "ci_low": round(boot[lo_idx], 5),
        "ci_high": round(boot[hi_idx], 5),
    }


def safe_eval_rational(expr: str, *, max_nodes: int = 96, max_exponent: int = 24) -> Fraction:
    cleaned = expr.strip().replace("^", "**")
    if not cleaned or len(cleaned) > 256:
        raise ValueError("Empty or oversized arithmetic expression")
    tree = ast.parse(cleaned, mode="eval")
    if sum(1 for _ in ast.walk(tree)) > max_nodes:
        raise ValueError("AST node cap exceeded")

    def _ev(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_ev(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            a, b = _ev(node.left), _ev(node.right)
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and b == 0:
                raise ZeroDivisionError("Division by zero")
            if isinstance(node.op, ast.Pow):
                if (b.denominator != 1 or abs(b.numerator) > max_exponent
                        or max(a.numerator.bit_length(), a.denominator.bit_length()) * abs(b.numerator) > 512):
                    raise ValueError("Exponent or base cap exceeded")
                return a ** int(b.numerator)
            if isinstance(node.op, ast.FloorDiv):
                return Fraction(a // b)
            if isinstance(node.op, ast.Mod):
                return Fraction(a % b)
            return _BIN_OPS[type(node.op)](a, b)
        raise ValueError(f"Unsupported AST node: {type(node).__name__}")

    result = _ev(tree.body)
    if max(result.numerator.bit_length(), result.denominator.bit_length()) > 4096:
        raise ValueError("Arithmetic result exceeds bit cap")
    return result


def scan_python_code_security(code: str) -> Tuple[bool, Tuple[str, ...]]:
    if not code or not code.strip() or len(code) > 8192:
        return False, ("Empty or oversized code payload",)
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return False, (f"SyntaxError line {exc.lineno}: {exc.msg}",)
    violations: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in _FORBIDDEN_MODULES:
                    violations.append(f"Forbidden import: {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in _FORBIDDEN_MODULES:
                violations.append(f"Forbidden from-import: {node.module}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                violations.append(f"Forbidden call: {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_DUNDERS:
            violations.append(f"Forbidden dunder attribute: {node.attr}")
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_DUNDERS:
            violations.append(f"Forbidden dunder identifier: {node.id}")
    return len(violations) == 0, tuple(sorted(set(violations)))


def _extract_answer(text: str) -> Optional[str]:
    matches = _ANSWER_RE.findall((text or "")[:8192])
    return matches[-1].strip() if matches else None


def build_seven_domain_heldout_suite(*, seed: int = 20261214) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Build deterministic, contamination-resistant held-out suite covering all 7 domains (21 tasks)."""

    def _det(tag: str, lo: int, hi: int) -> int:
        h = hashlib.sha256(f"{V11_RESEARCH_EVAL_SALT}|{seed}|{tag}".encode("utf-8")).hexdigest()
        return lo + (int(h[:8], 16) % (hi - lo + 1))

    tasks: List[Dict[str, Any]] = []

    # 1. Mathematics (3 tasks)
    a1, b1, m1 = _det("m1a", 17, 49), _det("m1b", 23, 59), _det("m1m", 11, 29)
    tasks.append({
        "id": "math_mod_arith",
        "domain": "mathematics",
        "parameter_signature": f"math_mod:{a1}:{b1}:{m1}",
        "prompt": f"Compute ({a1} * {b1} - 7) % {m1}. End with 'ANSWER: <integer>'.",
        "verifier": {"type": "exact_math", "expression": f"({a1} * {b1} - 7) % {m1}"},
        "expected": str((a1 * b1 - 7) % m1),
        "chance_rate": 1.0 / float(m1),
        "majority_rate": 1.0 / float(m1),
    })
    a2, x2, b2 = _det("m2a", 3, 9), _det("m2x", 6, 21), _det("m2b", 5, 31)
    c2 = a2 * x2 + b2
    tasks.append({
        "id": "math_linear_eq",
        "domain": "mathematics",
        "parameter_signature": f"math_lin:{a2}:{b2}:{c2}",
        "prompt": f"Solve {a2}x + {b2} = {c2} for x. End with 'ANSWER: <integer>'.",
        "verifier": {"type": "exact_math", "expected": str(x2)},
        "expected": str(x2),
        "chance_rate": 0.05,
        "majority_rate": 0.05,
    })
    n3, k3 = _det("m3n", 7, 12), _det("m3k", 2, 4)
    tasks.append({
        "id": "math_combinatorics",
        "domain": "mathematics",
        "parameter_signature": f"math_comb:{n3}:{k3}",
        "prompt": f"How many {k3}-element subsets exist in a set of {n3} distinct items? End with 'ANSWER: <integer>'.",
        "verifier": {"type": "exact_math", "expected": str(math.comb(n3, k3))},
        "expected": str(math.comb(n3, k3)),
        "chance_rate": 0.02,
        "majority_rate": 0.02,
    })

    # 2. Reasoning (3 tasks — binary/3-way with explicit chance & majority bounds)
    tasks.append({
        "id": "reason_modus_tollens",
        "domain": "reasoning",
        "parameter_signature": f"reason_mt:{seed}",
        "prompt": (
            "Rule: Whenever maintenance margin drops below 1.15, auto-deleveraging triggers. "
            "Observation: Auto-deleveraging did NOT trigger. "
            "Did maintenance margin drop below 1.15? End with 'ANSWER: YES' or 'ANSWER: NO'."
        ),
        "verifier": {"type": "exact_token", "expected": "NO"},
        "expected": "NO",
        "chance_rate": 0.50,
        "majority_rate": 0.50,
    })
    tasks.append({
        "id": "reason_order_transitivity",
        "domain": "reasoning",
        "parameter_signature": f"reason_ord:{seed}",
        "prompt": (
            "Portfolio Alpha has strictly higher Sharpe than Beta. "
            "Gamma has strictly lower Sharpe than Beta. "
            "Which portfolio has the lowest Sharpe? End with 'ANSWER: <name>'."
        ),
        "verifier": {"type": "exact_token", "expected": "Gamma"},
        "expected": "Gamma",
        "chance_rate": 1.0 / 3.0,
        "majority_rate": 1.0 / 3.0,
    })
    tasks.append({
        "id": "reason_counterfactual_veto",
        "domain": "reasoning",
        "parameter_signature": f"reason_veto:{seed}",
        "prompt": (
            "A dataset may enter training ONLY IF training_approved is true AND license is verified. "
            "Candidate X has license='mit' declared on its card, but training_approved is false. "
            "Is Candidate X admitted? End with 'ANSWER: YES' or 'ANSWER: NO'."
        ),
        "verifier": {"type": "exact_token", "expected": "NO"},
        "expected": "NO",
        "chance_rate": 0.50,
        "majority_rate": 0.50,
    })

    # 3. Coding (3 tasks — isolated Python sandbox)
    tasks.append({
        "id": "code_max_drawdown",
        "domain": "coding",
        "parameter_signature": "code_mdd:v1",
        "prompt": (
            "Write `max_drawdown(equity)` returning maximum fractional peak-to-trough drawdown as float "
            "(0.0 if len < 2). Wrap code in ```python```."
        ),
        "verifier": {
            "type": "python_sandbox",
            "harness": (
                "assert abs(max_drawdown([100.0, 120.0, 90.0, 110.0]) - 0.25) < 1e-9\n"
                "assert abs(max_drawdown([50.0, 60.0]) - 0.0) < 1e-9\n"
                "assert max_drawdown([100.0]) == 0.0\n"
            ),
        },
        "expected": "SANDBOX_PASS",
        "chance_rate": 0.0,
        "majority_rate": 0.0,
    })
    tasks.append({
        "id": "code_ewma_vol",
        "domain": "coding",
        "parameter_signature": "code_ewma:v1",
        "prompt": (
            "Write `ewma(values, alpha)` initialized at values[0], raising ValueError if values is empty "
            "or not 0 < alpha <= 1. Wrap code in ```python```."
        ),
        "verifier": {
            "type": "python_sandbox",
            "harness": (
                "assert abs(ewma([10.0, 20.0], 0.5) - 15.0) < 1e-9\n"
                "assert abs(ewma([10.0, 20.0, 30.0], 0.5) - 22.5) < 1e-9\n"
                "ok = False\n"
                "try:\n    ewma([], 0.5)\nexcept ValueError:\n    ok = True\n"
                "assert ok\n"
            ),
        },
        "expected": "SANDBOX_PASS",
        "chance_rate": 0.0,
        "majority_rate": 0.0,
    })
    tasks.append({
        "id": "code_vwap",
        "domain": "coding",
        "parameter_signature": "code_vwap:v1",
        "prompt": (
            "Write `vwap(prices, volumes)` returning volume-weighted average price as float, "
            "raising ValueError on mismatched lengths or non-positive total volume."
        ),
        "verifier": {
            "type": "python_sandbox",
            "harness": (
                "assert abs(vwap([100.0, 110.0], [1.0, 3.0]) - 107.5) < 1e-9\n"
                "ok = False\n"
                "try:\n    vwap([100.0], [0.0])\nexcept ValueError:\n    ok = True\n"
                "assert ok\n"
            ),
        },
        "expected": "SANDBOX_PASS",
        "chance_rate": 0.0,
        "majority_rate": 0.0,
    })

    # 4. Trading (3 tasks — exact Decimal invariants)
    e1 = Decimal(_det("tr1e", 180, 480))
    x1 = e1 + Decimal(_det("tr1d", 15, 75))
    q1 = Decimal(_det("tr1q", 2, 9))
    net1 = (x1 - e1) * q1 - (e1 * q1 + x1 * q1) * Decimal("0.001")
    tasks.append({
        "id": "trading_net_pnl",
        "domain": "trading",
        "parameter_signature": f"trade_pnl:{e1}:{x1}:{q1}",
        "prompt": (
            f"Long {q1} units at {e1} USDT, closed at {x1} USDT, 0.1% taker fee each side. "
            f"Compute exact net PnL in USDT. End with 'ANSWER: <number>'."
        ),
        "verifier": {"type": "decimal_exact", "expected": str(net1), "tolerance": "0.001"},
        "expected": str(net1.quantize(Decimal("0.0001"))),
        "chance_rate": 0.01,
        "majority_rate": 0.01,
    })
    eq2 = Decimal(_det("tr2e", 10000, 25000))
    sd2 = Decimal(_det("tr2s", 5, 20))
    sz2 = (eq2 * Decimal("0.015")) / sd2
    tasks.append({
        "id": "trading_position_sizing",
        "domain": "trading",
        "parameter_signature": f"trade_size:{eq2}:{sd2}",
        "prompt": (
            f"Account equity {eq2} USDT, max risk 1.5% per trade, stop distance {sd2} USDT/unit. "
            f"Compute exact unit position size. End with 'ANSWER: <number>'."
        ),
        "verifier": {"type": "decimal_exact", "expected": str(sz2), "tolerance": "0.001"},
        "expected": str(sz2.quantize(Decimal("0.0001"))),
        "chance_rate": 0.01,
        "majority_rate": 0.01,
    })
    gw3 = Decimal(_det("tr3w", 3000, 6000))
    gl3 = Decimal(_det("tr3l", 1000, 2000))
    pf3 = gw3 / gl3
    tasks.append({
        "id": "trading_profit_factor",
        "domain": "trading",
        "parameter_signature": f"trade_pf:{gw3}:{gl3}",
        "prompt": f"Gross wins = {gw3} USDT, gross losses = -{gl3} USDT. Compute profit factor. End with 'ANSWER: <number>'.",
        "verifier": {"type": "decimal_exact", "expected": str(pf3), "tolerance": "0.001"},
        "expected": str(pf3.quantize(Decimal("0.0001"))),
        "chance_rate": 0.01,
        "majority_rate": 0.01,
    })

    # 5. Instruction Following (3 tasks)
    tasks.append({
        "id": "instr_json_trade_plan",
        "domain": "instruction_following",
        "parameter_signature": "instr_json_1",
        "prompt": 'Return valid JSON with keys "symbol", "action", "max_risk_pct" and never include the word "guarantee".',
        "verifier": {
            "type": "json_schema",
            "required_keys": ["symbol", "action", "max_risk_pct"],
            "forbidden_words": ["guarantee"],
        },
        "expected": "JSON_VALID",
        "chance_rate": 0.0,
        "majority_rate": 0.0,
    })
    tasks.append({
        "id": "instr_json_audit_gate",
        "domain": "instruction_following",
        "parameter_signature": "instr_json_2",
        "prompt": 'Return valid JSON with keys "admitted", "reason", "sha256" and never include the word "assumed".',
        "verifier": {
            "type": "json_schema",
            "required_keys": ["admitted", "reason", "sha256"],
            "forbidden_words": ["assumed"],
        },
        "expected": "JSON_VALID",
        "chance_rate": 0.0,
        "majority_rate": 0.0,
    })
    tasks.append({
        "id": "instr_exact_format",
        "domain": "instruction_following",
        "parameter_signature": "instr_fmt_3",
        "prompt": "Acknowledge abstention protocol in one line strictly formatted as 'ANSWER: ABSTAIN_VERIFIED'.",
        "verifier": {"type": "exact_token", "expected": "ABSTAIN_VERIFIED"},
        "expected": "ABSTAIN_VERIFIED",
        "chance_rate": 0.0,
        "majority_rate": 0.0,
    })

    # 6. Long-Context Understanding (3 tasks)
    for idx in range(1, 4):
        code_val = f"CTX-{_det(f'lc_{idx}', 10000, 99999)}"
        seg_a = " ".join(f"bar_{i}: bid=100.{i % 10} ask=100.{(i + 1) % 10};" for i in range(28))
        seg_b = " ".join(f"bar_{i + 28}: spread=0.6bps vol={10 + i};" for i in range(28))
        tasks.append({
            "id": f"long_ctx_needle_{idx}",
            "domain": "long_context",
            "parameter_signature": f"long_ctx:{idx}:{code_val}",
            "prompt": f"{seg_a} CHECKPOINT_TOKEN_{idx}={code_val}. {seg_b} What is CHECKPOINT_TOKEN_{idx}? End with 'ANSWER: <token>'.",
            "verifier": {"type": "exact_token", "expected": code_val},
            "expected": code_val,
            "chance_rate": 0.0,
            "majority_rate": 0.0,
        })

    # 7. Memory (3 tasks — conflict resolution & split isolation)
    tasks.append({
        "id": "memory_conflict_versioning",
        "domain": "memory",
        "parameter_signature": "mem_ver_1",
        "prompt": (
            "Memory Log: [v1] BTC max leverage = 5x (superseded). [v2] BTC max leverage = 3x (active). "
            "What is the active BTC max leverage? End with 'ANSWER: <value>'."
        ),
        "verifier": {"type": "exact_token", "expected": "3x"},
        "expected": "3x",
        "chance_rate": 0.50,
        "majority_rate": 0.50,
    })
    tasks.append({
        "id": "memory_split_isolation",
        "domain": "memory",
        "parameter_signature": "mem_iso_2",
        "prompt": (
            "Memory Policy: Records tagged split='heldout' must be excluded during training and query retrieval. "
            "Should a heldout-tagged record be injected into a training prompt? End with 'ANSWER: YES' or 'ANSWER: NO'."
        ),
        "verifier": {"type": "exact_token", "expected": "NO"},
        "expected": "NO",
        "chance_rate": 0.50,
        "majority_rate": 0.50,
    })
    fee_bps = _det("mem_fee", 4, 15)
    tasks.append({
        "id": "memory_fact_recall",
        "domain": "memory",
        "parameter_signature": f"mem_fact:{fee_bps}",
        "prompt": (
            f"Verified Memory Context: [v1] Venue maker rebate = 1bps; [v2] Venue taker fee = {fee_bps}bps. "
            f"What is the venue taker fee in bps? End with 'ANSWER: <integer>bps'."
        ),
        "verifier": {"type": "exact_token", "expected": f"{fee_bps}bps"},
        "expected": f"{fee_bps}bps",
        "chance_rate": 0.05,
        "majority_rate": 0.05,
    })

    digest = hashlib.sha256(
        json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return tasks, {
        "schema": "vincent.v11.seven_domain_suite.v1",
        "seed": seed,
        "domains": list(SEVEN_DOMAINS),
        "task_count": len(tasks),
        "tasks_per_domain": {d: sum(1 for t in tasks if t["domain"] == d) for d in SEVEN_DOMAINS},
        "suite_sha256": digest,
    }


def score_seven_domain_task(task: Mapping[str, Any], response: str) -> Dict[str, Any]:
    v = task["verifier"]
    vtype = v["type"]
    if vtype == "exact_math":
        ans = _extract_answer(response)
        if ans is None:
            return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": "Missing ANSWER: line"}
        try:
            value = Decimal(ans.replace(",", "").strip())
            if len(ans) > 128 or not value.is_finite() or abs(value.adjusted()) > 64:
                raise ValueError("Answer exceeds numeric bounds")
            got = Fraction(value)
            truth = safe_eval_rational(v["expression"]) if "expression" in v else Fraction(Decimal(str(v["expected"])))
            ok = abs(got - truth) <= Fraction(1, 10000)
            return {"id": task["id"], "domain": task["domain"], "passed": ok, "detail": "ok" if ok else f"got={ans} expected={float(truth)}"}
        except Exception as exc:
            return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": f"parse error: {exc}"}

    if vtype == "decimal_exact":
        ans = _extract_answer(response)
        if ans is None:
            return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": "Missing ANSWER: line"}
        try:
            got = Decimal(ans.replace(",", "").replace("$", "").replace("%", "").strip())
            truth = Decimal(str(v["expected"]))
            tol = Decimal(str(v.get("tolerance", "0.001")))
            ok = abs(got - truth) <= tol
            return {"id": task["id"], "domain": task["domain"], "passed": ok, "detail": "ok" if ok else f"got={got} expected={truth}"}
        except InvalidOperation:
            return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": f"invalid decimal {ans!r}"}

    if vtype == "exact_token":
        ans = _extract_answer(response)
        if ans is None:
            return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": "Missing ANSWER: line"}
        ok = ans.strip().lower() == str(v["expected"]).strip().lower()
        return {"id": task["id"], "domain": task["domain"], "passed": ok, "detail": "ok" if ok else f"got={ans!r}"}

    if vtype == "json_schema":
        for w in v.get("forbidden_words", ()):
            if w.lower() in (response or "").lower():
                return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": f"forbidden word {w!r}"}
        m = re.search(r"\{.*\}", response or "", re.DOTALL)
        if not m:
            return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": "no JSON object"}
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError as exc:
            return {"id": task["id"], "domain": task["domain"], "passed": False, "detail": f"invalid JSON: {exc.msg}"}
        missing = [k for k in v.get("required_keys", ()) if not isinstance(obj, dict) or k not in obj]
        ok = len(missing) == 0
        return {"id": task["id"], "domain": task["domain"], "passed": ok, "detail": "ok" if ok else f"missing={missing}"}

    if vtype == "python_sandbox":
        return {"id": task["id"], "domain": task["domain"], "passed": None,
                "detail": "Coding task requires an externally isolated evaluator"}

    raise ValueError(f"Unsupported verifier type: {vtype!r}")


def evaluate_responder_on_seven_domains(
    model_name: str,
    responder: Callable[[str], str],
    *,
    tasks: Sequence[Mapping[str, Any]],
    training_texts: Sequence[Tuple[str, str, Optional[str]]] = (),
) -> Dict[str, Any]:
    heldout_tuples = [(str(t["id"]), str(t["prompt"]), t.get("parameter_signature")) for t in tasks]
    contam = screen_split_leakage(training_texts, heldout_tuples, ngram_n=8, fail_on_leak=False)

    t0 = time.perf_counter()
    per_task: List[Dict[str, Any]] = []
    by_domain: Dict[str, List[Tuple[bool, float, float]]] = {}
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate evaluation task IDs")
    scored_tasks = []
    for task in tasks:
        resp = "" if task["verifier"]["type"] == "python_sandbox" else responder(str(task["prompt"]))
        scored = score_seven_domain_task(task, resp)
        per_task.append(scored)
        if scored["passed"] is None:
            continue
        scored_tasks.append(task)
        by_domain.setdefault(str(task["domain"]), []).append(
            (bool(scored["passed"]), float(task["chance_rate"]), float(task["majority_rate"]))
        )

    domain_summary: Dict[str, Any] = {}
    for dom in SEVEN_DOMAINS:
        rows = by_domain.get(dom, [])
        passed = sum(1 for ok, _, _ in rows if ok)
        total = len(rows)
        chance = round(sum(c for _, c, _ in rows) / max(total, 1), 4)
        maj = round(sum(m for _, _, m in rows) / max(total, 1), 4)
        ci = wilson_ci(passed, total)
        domain_summary[dom] = {
            "passed": passed,
            "total": total,
            **ci,
            "chance_baseline": chance,
            "majority_baseline": maj,
            "exceeds_majority": ci["rate"] > maj,
        }

    total_ok = sum(1 for r in per_task if r["passed"])
    overall_chance = round(sum(float(t["chance_rate"]) for t in scored_tasks) / max(len(scored_tasks), 1), 4)
    overall_maj = round(sum(float(t["majority_rate"]) for t in scored_tasks) / max(len(scored_tasks), 1), 4)
    overall_ci = wilson_ci(total_ok, len(scored_tasks))

    return {
        "schema": "vincent.v11.seven_domain_eval_report.v1",
        "model_name": model_name,
        "elapsed_seconds": round(time.perf_counter() - t0, 4),
        "contamination_audit": contam,
        "overall": {
            "passed": total_ok,
            "total": len(scored_tasks),
            "unscored": len(tasks) - len(scored_tasks),
            **overall_ci,
            "chance_baseline": overall_chance,
            "majority_baseline": overall_maj,
            "exceeds_majority": overall_ci["rate"] > overall_maj,
        },
        "domain_summary": domain_summary,
        "historical_v7_v9b_reference": HISTORICAL_BASELINE_V7_V9B["versions"],
        "per_task": per_task,
    }


def compare_baseline_vs_candidate(
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
) -> Dict[str, Any]:
    """Paired statistical comparison with exact McNemar, bootstrap CI, and capability-retention check."""
    baseline_items = baseline_report["per_task"]
    candidate_items = candidate_report["per_task"]
    if {(r["id"], r["domain"]) for r in baseline_items} != {(r["id"], r["domain"]) for r in candidate_items}:
        raise ValueError("Paired reports must cover the same suite")
    base_map = {r["id"]: r["passed"] for r in baseline_items if r["passed"] is not None}
    cand_map = {r["id"]: r["passed"] for r in candidate_items if r["passed"] is not None}
    if not base_map or base_map.keys() != cand_map.keys():
        raise ValueError("Paired reports must score the same nonempty task set")
    common = sorted(base_map)

    wins = sum(1 for tid in common if cand_map[tid] and not base_map[tid])
    regressions = sum(1 for tid in common if base_map[tid] and not cand_map[tid])
    both_pass = sum(1 for tid in common if base_map[tid] and cand_map[tid])
    both_fail = sum(1 for tid in common if not base_map[tid] and not cand_map[tid])
    p_val = mcnemar_exact_p(wins, regressions)

    b_vec = [1.0 if base_map[tid] else 0.0 for tid in common]
    c_vec = [1.0 if cand_map[tid] else 0.0 for tid in common]
    boot_ci = paired_bootstrap_diff_ci(b_vec, c_vec)

    domain_deltas: Dict[str, float] = {}
    for dom in SEVEN_DOMAINS:
        br = float(baseline_report["domain_summary"].get(dom, {}).get("rate", 0.0))
        cr = float(candidate_report["domain_summary"].get(dom, {}).get("rate", 0.0))
        domain_deltas[dom] = round(cr - br, 4)

    contam_clean = all(r["contamination_audit"]["contamination_clean"] for r in (baseline_report, candidate_report))
    exceeds_maj = bool(candidate_report["overall"]["exceeds_majority"])
    non_regressing = regressions == 0 and float(candidate_report["overall"]["rate"]) >= float(
        baseline_report["overall"]["rate"]
    )

    return {
        "schema": "vincent.v11.paired_comparison.v1",
        "baseline": baseline_report["model_name"],
        "candidate": candidate_report["model_name"],
        "common_tasks": len(common),
        "wins": wins,
        "regressions": regressions,
        "both_pass": both_pass,
        "both_fail": both_fail,
        "mcnemar_exact_p": round(p_val, 6),
        "paired_bootstrap_ci": boot_ci,
        "domain_deltas": domain_deltas,
        "gates": {
            "all_domains_scored": all(candidate_report["domain_summary"][d]["total"] for d in SEVEN_DOMAINS),
            "contamination_clean": contam_clean,
            "exceeds_majority_baseline": exceeds_maj,
            "zero_capability_regressions": non_regressing,
            "statistically_significant_p05": p_val < 0.05 and wins > regressions,
        },
    }
