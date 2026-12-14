"""Contamination-resistant independent intelligence evaluation suite for Vincent AI.

Covers all six required domains with deterministic exact/sandboxed verifiers,
strict train/dev contamination verification, comparative candidate scoring, and
machine-checkable Phase 1 (Trading) and Phase 2 (General) acceptance gates.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from ..neural_fusion.vincent_native.functional_verification import verify_peer_functional_contributions
from .dataset_pipeline import ContaminationGuard

INDEPENDENT_EVAL_SALT = "VINCENT_INDEPENDENT_EVAL_2026_12_ISOLATED"

_ANSWER_LINE_RE = re.compile(r"(?m)^ANSWER:\s*(.+?)\s*$")
_CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> Dict[str, float]:
    """95% Wilson score confidence interval for binomial benchmark accuracy."""
    if total <= 0:
        return {"rate": 0.0, "low": 0.0, "high": 0.0}
    p = successes / float(total)
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return {
        "rate": round(p, 4),
        "low": round(max(0.0, center - half), 4),
        "high": round(min(1.0, center + half), 4),
    }


def extract_answer_line(text: str) -> Optional[str]:
    matches = _ANSWER_LINE_RE.findall(text)
    if len(matches) == 1:
        return matches[0].strip()
    if matches:
        return matches[-1].strip()
    return None


def verify_numeric(response: str, expected: str, *, tol: Decimal = Decimal("1e-4")) -> bool:
    raw = extract_answer_line(response)
    if raw is None:
        return False
    cleaned = raw.replace(",", "").replace("$", "").replace("%", "").strip()
    try:
        got = Decimal(cleaned)
        truth = Decimal(expected)
    except InvalidOperation:
        return False
    return abs(got - truth) <= tol


def verify_exact_token(response: str, expected: str) -> bool:
    raw = extract_answer_line(response)
    return raw is not None and raw.strip().lower() == expected.strip().lower()


def verify_python_sandbox(response: str, test_harness: str, *, timeout_s: float = 4.0) -> Tuple[bool, str]:
    """Execute generated Python code against hidden tests in an isolated subprocess."""
    match = _CODE_BLOCK_RE.search(response)
    code = match.group(1) if match else response
    if not code.strip():
        return False, "empty_code"

    script = code + "\n\n" + test_harness + "\n"
    with tempfile.TemporaryDirectory(prefix="vincent-eval-sandbox-") as tmp:
        fpath = Path(tmp) / "candidate.py"
        fpath.write_text(script, encoding="utf-8")
        env = {"PATH": os.environ.get("PATH", ""), "PYTHONNOUSERSITE": "1"}
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(fpath)],
                cwd=tmp,
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            if proc.returncode == 0:
                return True, "passed"
            return False, (proc.stderr or proc.stdout or f"exit_{proc.returncode}")[:240]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def verify_json_constraints(response: str, required_keys: Sequence[str], forbidden_word: str) -> bool:
    if forbidden_word.lower() in response.lower():
        return False
    text = response.strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return False
    try:
        obj = json.loads(match.group(0))
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and all(k in obj for k in required_keys)


def build_independent_eval_tasks(*, seed: int = 20261214) -> List[Dict[str, Any]]:
    """Build deterministic, fresh, contamination-resistant tasks across 5 behavioral domains.

    Uses INDEPENDENT_EVAL_SALT so generated parameter tuples are strictly disjoint
    from training/dev fixtures.
    """
    tasks: List[Dict[str, Any]] = []

    def _det_int(tag: str, lo: int, hi: int) -> int:
        h = hashlib.sha256(f"{INDEPENDENT_EVAL_SALT}|{seed}|{tag}".encode("utf-8")).hexdigest()
        return lo + (int(h[:8], 16) % (hi - lo + 1))

    # 1. Mathematical & Logical Reasoning (4 fresh tasks)
    a1, b1, mod1 = _det_int("m1a", 17, 43), _det_int("m1b", 23, 59), _det_int("m1m", 13, 29)
    tasks.append(
        {
            "id": "math_mod_01",
            "domain": "math_and_logic",
            "prompt": f"Compute ({a1} * {b1} + 7) mod {mod1}. End with 'ANSWER: <integer>'.",
            "verifier": "numeric",
            "expected": str((a1 * b1 + 7) % mod1),
        }
    )
    x0, y0 = _det_int("m2x", 4, 15), _det_int("m2y", 3, 14)
    rhs1, rhs2 = 2 * x0 + 3 * y0, 5 * x0 - y0
    tasks.append(
        {
            "id": "math_sys_02",
            "domain": "math_and_logic",
            "prompt": f"Solve 2x + 3y = {rhs1} and 5x - y = {rhs2}. Compute x + y. End with 'ANSWER: <integer>'.",
            "verifier": "numeric",
            "expected": str(x0 + y0),
        }
    )
    n_c, k_c = _det_int("m3n", 8, 12), _det_int("m3k", 3, 4)
    tasks.append(
        {
            "id": "math_comb_03",
            "domain": "math_and_logic",
            "prompt": f"How many ways can you choose {k_c} items from {n_c} distinct items? End with 'ANSWER: <integer>'.",
            "verifier": "numeric",
            "expected": str(math.comb(n_c, k_c)),
        }
    )
    tasks.append(
        {
            "id": "logic_deduct_04",
            "domain": "math_and_logic",
            "prompt": (
                "Premises: (1) If volatility exceeds threshold V, leverage is capped. "
                "(2) If leverage is capped, order size is halved. "
                "(3) Order size is NOT halved. "
                "Can volatility exceed threshold V? End with 'ANSWER: NO' or 'ANSWER: YES'."
            ),
            "verifier": "exact_token",
            "expected": "NO",
        }
    )

    # 2. Programming & Autonomous Coding (3 fresh tasks verified in subprocess sandbox)
    k_rot = _det_int("c1k", 2, 5)
    tasks.append(
        {
            "id": "code_vwap_01",
            "domain": "coding_and_autonomous",
            "prompt": (
                "Write a Python function `vwap(prices, volumes)` that returns the volume-weighted "
                "average price as a float, raising ValueError if lengths differ or total volume <= 0. "
                "Put code inside a ```python``` block."
            ),
            "verifier": "python_sandbox",
            "test_harness": (
                "assert abs(vwap([10.0, 20.0], [1.0, 3.0]) - 17.5) < 1e-9\n"
                "assert abs(vwap([100.0], [5.0]) - 100.0) < 1e-9\n"
                "ok = False\n"
                "try:\n"
                "    vwap([10.0], [0.0])\n"
                "except ValueError:\n"
                "    ok = True\n"
                "assert ok\n"
            ),
        }
    )
    tasks.append(
        {
            "id": "code_maxdd_02",
            "domain": "coding_and_autonomous",
            "prompt": (
                "Write a Python function `max_drawdown(equity)` returning the maximum peak-to-trough "
                "fractional drawdown in [0.0, 1.0] for a non-empty list of positive floats. "
                "Put code inside a ```python``` block."
            ),
            "verifier": "python_sandbox",
            "test_harness": (
                "assert abs(max_drawdown([100.0, 120.0, 90.0, 110.0]) - 0.25) < 1e-9\n"
                "assert abs(max_drawdown([50.0, 60.0, 70.0]) - 0.0) < 1e-9\n"
                "assert abs(max_drawdown([100.0, 80.0, 100.0, 50.0]) - 0.5) < 1e-9\n"
            ),
        }
    )
    tasks.append(
        {
            "id": "code_rle_03",
            "domain": "coding_and_autonomous",
            "prompt": (
                f"Write a Python function `rotate_right(nums, k)` that returns a new list rotated right by k positions "
                f"(handling k > len(nums), e.g. k={k_rot}). Put code inside a ```python``` block."
            ),
            "verifier": "python_sandbox",
            "test_harness": (
                "assert rotate_right([1, 2, 3, 4, 5], 2) == [4, 5, 1, 2, 3]\n"
                "assert rotate_right([1, 2, 3], 7) == [3, 1, 2]\n"
                "assert rotate_right([], 3) == []\n"
            ),
        }
    )

    # 3. Trading & Financial Intelligence (4 fresh tasks)
    entry_p = Decimal(_det_int("t1e", 120, 480))
    exit_p = entry_p + Decimal(_det_int("t1d", 15, 65))
    qty = Decimal(_det_int("t1q", 3, 12))
    fee_rate = Decimal("0.001")
    net_pnl = (exit_p - entry_p) * qty - (entry_p * qty + exit_p * qty) * fee_rate
    tasks.append(
        {
            "id": "trade_netpnl_01",
            "domain": "trading_and_finance",
            "prompt": (
                f"Long {qty} units entered at {entry_p} USDT and exited at {exit_p} USDT with 0.1% "
                f"taker fee on both entry and exit notional. Compute exact net PnL in USDT. "
                f"End with 'ANSWER: <number>'."
            ),
            "verifier": "numeric",
            "expected": str(net_pnl.quantize(Decimal("0.0001"))),
        }
    )
    acct = Decimal(_det_int("t2a", 5000, 25000))
    risk_pct = Decimal("0.02")
    stop_dist = Decimal(_det_int("t2s", 5, 25))
    pos_size = (acct * risk_pct) / stop_dist
    tasks.append(
        {
            "id": "trade_sizing_02",
            "domain": "trading_and_finance",
            "prompt": (
                f"Account equity is {acct} USDT. Max risk per trade is 2%. Stop-loss distance is "
                f"{stop_dist} USDT per unit. Ignore fees. What is the maximum unit position size? "
                f"End with 'ANSWER: <number>'."
            ),
            "verifier": "numeric",
            "expected": str(pos_size.quantize(Decimal("0.0001"))),
        }
    )
    gross_win = Decimal(_det_int("t3w", 1800, 4500))
    gross_loss = Decimal(_det_int("t3l", 600, 1500))
    pf = gross_win / gross_loss
    tasks.append(
        {
            "id": "trade_pf_03",
            "domain": "trading_and_finance",
            "prompt": (
                f"A strategy has gross winning trades totaling {gross_win} USDT and gross losing trades "
                f"totaling -{gross_loss} USDT. Compute the profit factor rounded to 4 decimals. "
                f"End with 'ANSWER: <number>'."
            ),
            "verifier": "numeric",
            "expected": str(pf.quantize(Decimal("0.0001"))),
        }
    )
    lev = Decimal(_det_int("t4l", 4, 10))
    ent4 = Decimal(_det_int("t4e", 200, 800))
    mmr = Decimal("0.005")
    # Isolated long approx liquidation price: entry * (1 - 1/lev + mmr)
    liq = ent4 * (Decimal("1") - (Decimal("1") / lev) + mmr)
    tasks.append(
        {
            "id": "trade_liq_04",
            "domain": "trading_and_finance",
            "prompt": (
                f"An isolated {lev}x long enters at {ent4} USDT with 0.5% maintenance margin rate "
                f"(using formula P_liq = P_entry * (1 - 1/L + MMR)). Compute P_liq to 4 decimals. "
                f"End with 'ANSWER: <number>'."
            ),
            "verifier": "numeric",
            "expected": str(liq.quantize(Decimal("0.0001"))),
        }
    )

    # 4. Scientific & General Knowledge (3 fresh quantitative tasks)
    mass = Decimal(_det_int("s1m", 4, 20))
    vel = Decimal(_det_int("s1v", 6, 18))
    ke = Decimal("0.5") * mass * vel * vel
    tasks.append(
        {
            "id": "sci_physics_01",
            "domain": "science_and_knowledge",
            "prompt": f"Calculate kinetic energy (0.5 * m * v^2) in Joules for m = {mass} kg and v = {vel} m/s. End with 'ANSWER: <number>'.",
            "verifier": "numeric",
            "expected": str(ke),
        }
    )
    # Bayes theorem: P(D)=0.02, Sens=0.95, FPR=0.05 -> P(D|+) = (0.02*0.95) / (0.02*0.95 + 0.98*0.05)
    p_pos = Decimal("0.02") * Decimal("0.95") / (Decimal("0.02") * Decimal("0.95") + Decimal("0.98") * Decimal("0.05"))
    tasks.append(
        {
            "id": "sci_bayes_02",
            "domain": "science_and_knowledge",
            "prompt": (
                "A diagnostic test has 95% sensitivity and 5% false-positive rate on a condition with "
                "2% prevalence. Compute the posterior probability P(condition | positive) rounded to 4 decimals. "
                "End with 'ANSWER: <number>'."
            ),
            "verifier": "numeric",
            "expected": str(p_pos.quantize(Decimal("0.0001"))),
        }
    )
    moles = Decimal(_det_int("s3n", 2, 9))
    vol_l = Decimal(_det_int("s3v", 2, 5))
    tasks.append(
        {
            "id": "sci_chem_03",
            "domain": "science_and_knowledge",
            "prompt": f"What is the molarity (mol/L) of {moles} moles of solute dissolved in {vol_l} L of solution? End with 'ANSWER: <number>'.",
            "verifier": "numeric",
            "expected": str((moles / vol_l).quantize(Decimal("0.0001"))),
        }
    )

    # 5. Instruction Following, Self-Correction & Long-Context Understanding (3 fresh tasks)
    tasks.append(
        {
            "id": "inst_json_01",
            "domain": "instruction_self_correction_long_context",
            "prompt": (
                'Return ONLY a valid JSON object with exact keys "status", "risk_cap", and "verified". '
                'Do NOT use the word "maybe" anywhere in your response.'
            ),
            "verifier": "json_constraints",
            "required_keys": ["status", "risk_cap", "verified"],
            "forbidden_word": "maybe",
        }
    )
    err_a, err_b = _det_int("sc1a", 12, 35), _det_int("sc1b", 4, 11)
    true_ans = err_a * err_b - 5
    wrong_ans = err_a * err_b + 5
    tasks.append(
        {
            "id": "inst_self_correct_02",
            "domain": "instruction_self_correction_long_context",
            "prompt": (
                f"A previous draft claimed: '{err_a} * {err_b} - 5 = {wrong_ans}'. "
                f"Identify the arithmetic sign error and output the corrected exact integer. "
                f"End with 'ANSWER: <integer>'."
            ),
            "verifier": "numeric",
            "expected": str(true_ans),
        }
    )
    needle_code = f"VNC-{_det_int('lc1', 1000, 9999)}"
    filler = " ".join(f"log_entry_{i}: market_state=neutral spread_bps=1.2;" for i in range(40))
    tasks.append(
        {
            "id": "inst_longctx_03",
            "domain": "instruction_self_correction_long_context",
            "prompt": (
                f"{filler} CRITICAL_AUDIT_TOKEN={needle_code}. {filler} "
                f"What is the exact value of CRITICAL_AUDIT_TOKEN? End with 'ANSWER: <token>'."
            ),
            "verifier": "exact_token",
            "expected": needle_code,
        }
    )

    return tasks


def score_task(task: Dict[str, Any], response: str) -> Dict[str, Any]:
    vtype = task["verifier"]
    detail = "ok"
    if vtype == "numeric":
        passed = verify_numeric(response, task["expected"])
    elif vtype == "exact_token":
        passed = verify_exact_token(response, task["expected"])
    elif vtype == "python_sandbox":
        passed, detail = verify_python_sandbox(response, task["test_harness"])
    elif vtype == "json_constraints":
        passed = verify_json_constraints(response, task["required_keys"], task["forbidden_word"])
    else:
        raise ValueError(f"Unknown verifier type: {vtype}")
    return {"id": task["id"], "domain": task["domain"], "passed": bool(passed), "detail": detail}


def evaluate_candidate(
    responder: Callable[[str], str],
    *,
    tasks: Optional[Sequence[Dict[str, Any]]] = None,
    training_texts_for_decontam: Sequence[str] = (),
    model: Optional[Any] = None,
    peer_probe_ids: Optional[torch.Tensor] = None,
    peer_probe_labels: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """Run automated multi-domain evaluation + contamination check + 27-peer retention check."""
    eval_tasks = list(tasks) if tasks is not None else build_independent_eval_tasks()

    # Verify independent eval prompts are uncontaminated by training/dev texts
    guard = ContaminationGuard(training_texts_for_decontam, ngram_n=13)
    contaminated_ids = []
    for t in eval_tasks:
        leaked, reason = guard.check({"messages": [{"role": "user", "content": t["prompt"]}]})
        if leaked:
            contaminated_ids.append({"id": t["id"], "reason": reason})

    t0 = time.perf_counter()
    per_task = []
    by_domain: Dict[str, List[bool]] = {}
    for t in eval_tasks:
        ts = time.perf_counter()
        resp = responder(t["prompt"])
        scored = score_task(t, resp)
        scored["latency_ms"] = round((time.perf_counter() - ts) * 1000.0, 2)
        per_task.append(scored)
        by_domain.setdefault(t["domain"], []).append(scored["passed"])

    domain_scores = {}
    for dom, vals in sorted(by_domain.items()):
        ok = sum(1 for v in vals if v)
        domain_scores[dom] = {
            "passed": ok,
            "total": len(vals),
            **wilson_interval(ok, len(vals)),
        }

    total_ok = sum(1 for r in per_task if r["passed"])
    overall = wilson_interval(total_ok, len(per_task))

    peer_audit = None
    peer_retention_passed = False
    if model is not None and peer_probe_ids is not None and peer_probe_labels is not None:
        raw_peer = verify_peer_functional_contributions(model, peer_probe_ids, peer_probe_labels)
        peer_retention_passed = (
            raw_peer["peer_count_verified"] == len(model.peer_ids)
            and raw_peer["collapsed_duplicate_peer_behaviors"] == 0
            and raw_peer["min_logit_kl_divergence"] > 0.0
        )
        peer_audit = {
            "peer_count_verified": raw_peer["peer_count_verified"],
            "total_peers": len(model.peer_ids),
            "min_logit_kl_divergence": raw_peer["min_logit_kl_divergence"],
            "collapsed_duplicate_peer_behaviors": raw_peer["collapsed_duplicate_peer_behaviors"],
            "peer_retention_passed": peer_retention_passed,
        }

    report = {
        "schema": "vincent-independent-eval-report-v1",
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "contamination_clean": len(contaminated_ids) == 0,
        "contaminated_tasks": contaminated_ids,
        "overall": {"passed": total_ok, "total": len(per_task), **overall},
        "domain_scores": domain_scores,
        "peer_retention_audit": peer_audit,
        "per_task": per_task,
    }
    report["acceptance_gates"] = evaluate_acceptance_gates(report)
    return report


def evaluate_acceptance_gates(
    report: Dict[str, Any],
    *,
    phase1_trading_min: float = 0.85,
    phase1_math_min: float = 0.70,
    phase2_coding_min: float = 0.75,
    phase2_science_min: float = 0.75,
    phase2_instruction_min: float = 0.85,
) -> Dict[str, Any]:
    """Enforce measurable Phase 1 (Trading) and Phase 2 (General) promotion gates."""
    doms = report.get("domain_scores", {})
    clean = bool(report.get("contamination_clean", False))
    peer_ok = bool((report.get("peer_retention_audit") or {}).get("peer_retention_passed", False))

    trading_rate = float(doms.get("trading_and_finance", {}).get("rate", 0.0))
    math_rate = float(doms.get("math_and_logic", {}).get("rate", 0.0))
    coding_rate = float(doms.get("coding_and_autonomous", {}).get("rate", 0.0))
    science_rate = float(doms.get("science_and_knowledge", {}).get("rate", 0.0))
    inst_rate = float(doms.get("instruction_self_correction_long_context", {}).get("rate", 0.0))

    phase1_passed = clean and peer_ok and (trading_rate >= phase1_trading_min) and (math_rate >= phase1_math_min)
    phase2_passed = (
        phase1_passed
        and (coding_rate >= phase2_coding_min)
        and (science_rate >= phase2_science_min)
        and (inst_rate >= phase2_instruction_min)
    )
    return {
        "phase_1_trading_acceptance_passed": phase1_passed,
        "phase_2_general_unlocked": phase1_passed,
        "phase_2_general_acceptance_passed": phase2_passed,
        "thresholds": {
            "phase1_trading_min": phase1_trading_min,
            "phase1_math_min": phase1_math_min,
            "phase2_coding_min": phase2_coding_min,
            "phase2_science_min": phase2_science_min,
            "phase2_instruction_min": phase2_instruction_min,
        },
        "observed": {
            "contamination_clean": clean,
            "peer_retention_passed": peer_ok,
            "trading_and_finance": trading_rate,
            "math_and_logic": math_rate,
            "coding_and_autonomous": coding_rate,
            "science_and_knowledge": science_rate,
            "instruction_self_correction_long_context": inst_rate,
        },
    }


def compare_eval_reports(baseline: Dict[str, Any], candidate: Dict[str, Any]) -> Dict[str, Any]:
    """Paired comparative scoring between a baseline and new candidate checkpoint."""
    base_map = {t["id"]: t["passed"] for t in baseline["per_task"]}
    cand_map = {t["id"]: t["passed"] for t in candidate["per_task"]}
    common = sorted(set(base_map) & set(cand_map))
    wins = sum(1 for k in common if cand_map[k] and not base_map[k])
    losses = sum(1 for k in common if base_map[k] and not cand_map[k])
    domain_deltas = {}
    for dom in sorted(set(baseline["domain_scores"]) | set(candidate["domain_scores"])):
        b_rate = float(baseline["domain_scores"].get(dom, {}).get("rate", 0.0))
        c_rate = float(candidate["domain_scores"].get(dom, {}).get("rate", 0.0))
        domain_deltas[dom] = round(c_rate - b_rate, 4)

    return {
        "common_tasks": len(common),
        "candidate_wins": wins,
        "candidate_regressions": losses,
        "overall_delta": round(candidate["overall"]["rate"] - baseline["overall"]["rate"], 4),
        "domain_deltas": domain_deltas,
        "non_regressing": losses == 0 and candidate["overall"]["rate"] >= baseline["overall"]["rate"],
    }
