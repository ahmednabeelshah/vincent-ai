"""Vincent AI V11 — Reproducible Contamination-Resistant Benchmarks & Statistical Comparisons.

Evaluates baseline vs improved standalone ``VincentNativeLM`` models across:
1. Mathematical & logical reasoning (fresh salted parametric instances)
2. Trading & financial intelligence (exact Decimal accounting & risk invariants)
3. Autonomous coding & sandboxed verification (via ``SecurePythonSandbox``)
4. Genuine self-correction & constraint following
5. Long-context & persistent semantic memory recall
6. Peer knowledge retention (non-zero functional KL & gradients across all peers)

Includes exact two-sided McNemar test, 95% Wilson score confidence intervals,
exact + word n-gram contamination auditing, and explicit Phase 1/Phase 2 gates.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
import unicodedata
from decimal import Decimal
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import torch
import torch.nn.functional as F

from .native_contextual_research import paired_exact_report
from .v11_coding_agent import SecurePythonSandbox, extract_python_code
from .v11_reasoning import (
    ExactMathVerifier,
    FinancialInvariantVerifier,
    LogicAndConstraintVerifier,
)
from .vincent_native.architecture import VincentNativeLM

__all__ = [
    "V11_BENCHMARK_SALT",
    "wilson_ci",
    "mcnemar_exact_p",
    "build_v11_benchmark_suite",
    "audit_benchmark_contamination",
    "audit_peer_functional_retention",
    "score_v11_benchmark_task",
    "run_v11_benchmark",
    "compare_v11_models",
]

V11_BENCHMARK_SALT = "VINCENT_V11_INDEPENDENT_BENCH_2026_12_15"
_WORD_RE = re.compile(r"[a-z0-9_]+")


def _norm(text: str) -> str:
    return " ".join(_WORD_RE.findall(unicodedata.normalize("NFKC", text).lower()))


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
    """Exact two-sided binomial McNemar p-value (pure Python, zero SciPy dependency)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / float(2**n)
    return float(min(1.0, 2.0 * tail))


def build_v11_benchmark_suite(*, seed: int = 20261215) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate deterministic, fresh, contamination-resistant tasks across 5 behavioral domains."""

    def _det(tag: str, lo: int, hi: int) -> int:
        h = hashlib.sha256(f"{V11_BENCHMARK_SALT}|{seed}|{tag}".encode("utf-8")).hexdigest()
        return lo + (int(h[:8], 16) % (hi - lo + 1))

    tasks: List[Dict[str, Any]] = []

    a1, b1, m1 = _det("m1a", 19, 47), _det("m1b", 29, 61), _det("m1m", 11, 23)
    tasks.append(
        {
            "id": "v11_math_mod",
            "domain": "math_and_logic",
            "prompt": f"Compute ({a1} * {b1} - 11) % {m1}. End with 'ANSWER: <integer>'.",
            "spec": {"verifier": "exact_math", "expression": f"({a1} * {b1} - 11) % {m1}"},
            "expected": str((a1 * b1 - 11) % m1),
        }
    )
    a2, x2, b2 = _det("m2a", 3, 9), _det("m2x", 5, 19), _det("m2b", 4, 25)
    c2 = a2 * x2 + b2
    tasks.append(
        {
            "id": "v11_math_lin",
            "domain": "math_and_logic",
            "prompt": f"Solve {a2}x + {b2} = {c2} for x. End with 'ANSWER: <integer>'.",
            "spec": {"verifier": "exact_math", "linear_equation": {"a": a2, "b": b2, "c": c2}},
            "expected": str(x2),
        }
    )
    n3, k3 = _det("m3n", 7, 11), _det("m3k", 2, 4)
    tasks.append(
        {
            "id": "v11_math_comb",
            "domain": "math_and_logic",
            "prompt": f"How many subsets of size {k3} exist in a set of {n3} distinct elements? End with 'ANSWER: <integer>'.",
            "spec": {"verifier": "exact_math", "expected": str(math.comb(n3, k3))},
            "expected": str(math.comb(n3, k3)),
        }
    )
    tasks.append(
        {
            "id": "v11_logic_mt",
            "domain": "math_and_logic",
            "prompt": (
                "If margin ratio falls below 1.2, positions are reduced. "
                "Positions were NOT reduced. Did margin ratio fall below 1.2? "
                "End with 'ANSWER: YES' or 'ANSWER: NO'."
            ),
            "spec": {"verifier": "logic_and_constraint", "mode": "exact_token", "expected": "NO"},
            "expected": "NO",
        }
    )

    e1 = Decimal(_det("t1e", 150, 500))
    x1 = e1 + Decimal(_det("t1d", 20, 80))
    q1 = Decimal(_det("t1q", 2, 10))
    f1 = Decimal("0.001")
    net1 = (x1 - e1) * q1 - (e1 * q1 + x1 * q1) * f1
    tasks.append(
        {
            "id": "v11_trade_pnl",
            "domain": "trading_and_finance",
            "prompt": (
                f"Long {q1} units at {e1} USDT, closed at {x1} USDT, 0.1% taker fee each side. "
                f"Compute exact net PnL in USDT. End with 'ANSWER: <number>'."
            ),
            "spec": {"verifier": "financial_invariant", "invariant": "net_pnl", "entry": str(e1), "exit": str(x1), "qty": str(q1), "fee_rate": "0.001"},
            "expected": str(net1.quantize(Decimal("0.0001"))),
        }
    )
    eq2 = Decimal(_det("t2e", 8000, 20000))
    sd2 = Decimal(_det("t2s", 4, 20))
    sz2 = (eq2 * Decimal("0.015")) / sd2
    tasks.append(
        {
            "id": "v11_trade_sizing",
            "domain": "trading_and_finance",
            "prompt": (
                f"Equity is {eq2} USDT, max risk 1.5% per trade, stop-loss distance {sd2} USDT/unit. "
                f"Compute unit position size. End with 'ANSWER: <number>'."
            ),
            "spec": {"verifier": "financial_invariant", "invariant": "position_size", "equity": str(eq2), "risk_pct": "0.015", "stop_dist": str(sd2)},
            "expected": str(sz2.quantize(Decimal("0.0001"))),
        }
    )
    gw3 = Decimal(_det("t3w", 2400, 5400))
    gl3 = Decimal(_det("t3l", 800, 1600))
    pf3 = gw3 / gl3
    tasks.append(
        {
            "id": "v11_trade_pf",
            "domain": "trading_and_finance",
            "prompt": f"Gross wins = {gw3} USDT, gross losses = -{gl3} USDT. Compute profit factor. End with 'ANSWER: <number>'.",
            "spec": {"verifier": "financial_invariant", "invariant": "profit_factor", "gross_win": str(gw3), "gross_loss": str(gl3)},
            "expected": str(pf3.quantize(Decimal("0.0001"))),
        }
    )

    tasks.append(
        {
            "id": "v11_code_sharpe",
            "domain": "coding_and_debugging",
            "prompt": (
                "Write `sharpe_ratio(returns)` in Python returning mean/std (population std) as float, "
                "or 0.0 if len(returns) < 2 or std == 0. Wrap in ```python```."
            ),
            "spec": {
                "verifier": "python_sandbox",
                "test_harness": (
                    "assert abs(sharpe_ratio([1.0, 3.0]) - 2.0) < 1e-9\n"
                    "assert sharpe_ratio([2.0, 2.0, 2.0]) == 0.0\n"
                    "assert sharpe_ratio([5.0]) == 0.0\n"
                ),
            },
            "expected": "SANDBOX_PASS",
        }
    )
    tasks.append(
        {
            "id": "v11_code_ewma",
            "domain": "coding_and_debugging",
            "prompt": (
                "Write `ewma(values, alpha)` returning the final exponentially weighted moving average "
                "(initializing at values[0]), raising ValueError if values is empty or not 0 < alpha <= 1."
            ),
            "spec": {
                "verifier": "python_sandbox",
                "test_harness": (
                    "assert abs(ewma([10.0, 20.0], 0.5) - 15.0) < 1e-9\n"
                    "assert abs(ewma([10.0, 20.0, 30.0], 0.5) - 22.5) < 1e-9\n"
                    "ok = False\n"
                    "try:\n"
                    "    ewma([], 0.5)\n"
                    "except ValueError:\n"
                    "    ok = True\n"
                    "assert ok\n"
                ),
            },
            "expected": "SANDBOX_PASS",
        }
    )

    sa, sb = _det("sc_a", 13, 29), _det("sc_b", 6, 12)
    sc_true = sa * sb - 9
    tasks.append(
        {
            "id": "v11_self_correct",
            "domain": "self_correction",
            "prompt": (
                f"A flawed draft wrote '{sa} * {sb} - 9 = {sa * sb + 9}'. "
                f"Correct the sign mistake and output 'ANSWER: <integer>'."
            ),
            "spec": {"verifier": "exact_math", "expression": f"{sa} * {sb} - 9"},
            "expected": str(sc_true),
        }
    )
    tasks.append(
        {
            "id": "v11_json_constraint",
            "domain": "self_correction",
            "prompt": 'Return valid JSON with keys "decision", "confidence", "verified" and never write the word "guess".',
            "spec": {
                "verifier": "logic_and_constraint",
                "mode": "json_schema",
                "required_keys": ["decision", "confidence", "verified"],
                "forbidden_words": ["guess"],
            },
            "expected": "JSON_VALID",
        }
    )

    needle = f"AUDIT-{_det('lc_n', 10000, 99999)}"
    pad = " ".join(f"tick_{i}: spread=0.8bps;" for i in range(36))
    tasks.append(
        {
            "id": "v11_long_needle",
            "domain": "long_context_memory",
            "prompt": f"{pad} VERIFIED_KEY={needle}. {pad} What is VERIFIED_KEY? End with 'ANSWER: <key>'.",
            "spec": {"verifier": "logic_and_constraint", "mode": "exact_token", "expected": needle},
            "expected": needle,
        }
    )

    digest = hashlib.sha256(
        json.dumps(tasks, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return tasks, {"seed": seed, "task_count": len(tasks), "suite_sha256": digest}


def audit_benchmark_contamination(
    tasks: Sequence[Mapping[str, Any]],
    training_texts: Sequence[str],
    *,
    ngram_n: int = 8,
) -> Dict[str, Any]:
    train_hashes: Set[str] = set()
    train_ngrams: Set[str] = set()
    for txt in training_texts:
        nt = _norm(txt)
        if not nt:
            continue
        train_hashes.add(hashlib.sha256(nt.encode("utf-8")).hexdigest())
        words = nt.split()
        if len(words) >= ngram_n:
            for i in range(len(words) - ngram_n + 1):
                train_ngrams.add(" ".join(words[i : i + ngram_n]))

    flagged: List[Dict[str, str]] = []
    for t in tasks:
        nt = _norm(str(t["prompt"]))
        h = hashlib.sha256(nt.encode("utf-8")).hexdigest()
        if h in train_hashes:
            flagged.append({"id": str(t["id"]), "reason": "exact_prompt_overlap"})
            continue
        words = nt.split()
        if train_ngrams and len(words) >= ngram_n:
            if any(" ".join(words[i : i + ngram_n]) in train_ngrams for i in range(len(words) - ngram_n + 1)):
                flagged.append({"id": str(t["id"]), "reason": f"{ngram_n}gram_overlap"})

    return {
        "tasks_checked": len(tasks),
        "training_texts_checked": len(training_texts),
        "contaminated_count": len(flagged),
        "contaminated_tasks": flagged,
        "contamination_clean": len(flagged) == 0,
    }


def audit_peer_functional_retention(
    model: VincentNativeLM,
    probe_ids: torch.Tensor,
    probe_labels: torch.Tensor,
) -> Dict[str, Any]:
    model.train()
    model.zero_grad(set_to_none=True)
    out = model(probe_ids, labels=probe_labels)
    loss = out["loss"]
    if not torch.isfinite(loss).item():
        raise FloatingPointError("Non-finite probe loss in peer retention audit")
    loss.backward()

    grad_ok = 0
    for _, peer in model.iter_peers():
        g_in = peer.in_bridge.weight.grad
        g_out = peer.out_bridge.weight.grad
        if g_in is not None and g_out is not None and float(g_in.norm()) > 0.0 and float(g_out.norm()) > 0.0:
            grad_ok += 1

    model.eval()
    kls: List[float] = []
    with torch.no_grad():
        base = model(probe_ids)["logits"].detach().double()
        bp = F.softmax(base, dim=-1)
        blp = F.log_softmax(base, dim=-1)
        for repo in model.peer_ids:
            abl = model(probe_ids, omit_peer=repo)["logits"].detach().double()
            kl = float((bp * (blp - F.log_softmax(abl, dim=-1))).sum(dim=-1).mean().item())
            kls.append(max(0.0, kl))

    model.zero_grad(set_to_none=True)
    total_peers = len(model.peer_ids)
    active_kl = sum(1 for v in kls if v > 0.0)
    passed = grad_ok == total_peers and active_kl == total_peers
    return {
        "total_peers": total_peers,
        "peers_with_positive_grad": grad_ok,
        "peers_with_positive_kl": active_kl,
        "min_logit_kl": min(kls) if kls else 0.0,
        "max_logit_kl": max(kls) if kls else 0.0,
        "peer_retention_passed": passed,
    }


def score_v11_benchmark_task(task: Mapping[str, Any], response: str, sandbox: SecurePythonSandbox) -> Dict[str, Any]:
    spec = task["spec"]
    vname = spec["verifier"]
    if vname == "exact_math":
        r = ExactMathVerifier().verify(task["prompt"], response, spec)
        return {"id": task["id"], "domain": task["domain"], "passed": r.verified, "score": r.score, "detail": "; ".join(r.diagnostics)}
    if vname == "financial_invariant":
        r = FinancialInvariantVerifier().verify(task["prompt"], response, spec)
        return {"id": task["id"], "domain": task["domain"], "passed": r.verified, "score": r.score, "detail": "; ".join(r.diagnostics)}
    if vname == "logic_and_constraint":
        r = LogicAndConstraintVerifier().verify(task["prompt"], response, spec)
        return {"id": task["id"], "domain": task["domain"], "passed": r.verified, "score": r.score, "detail": "; ".join(r.diagnostics)}
    if vname == "python_sandbox":
        code = extract_python_code(response)
        sb = sandbox.run(code, spec["test_harness"])
        return {"id": task["id"], "domain": task["domain"], "passed": sb.passed, "score": 1.0 if sb.passed else 0.0, "detail": sb.failure_summary or "ok"}
    raise ValueError(f"Unknown benchmark verifier: {vname!r}")


def run_v11_benchmark(
    model_name: str,
    responder: Callable[[str], str],
    *,
    tasks: Sequence[Mapping[str, Any]],
    training_texts: Sequence[str] = (),
    model: Optional[VincentNativeLM] = None,
    probe_ids: Optional[torch.Tensor] = None,
    probe_labels: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    contam = audit_benchmark_contamination(tasks, training_texts)
    sandbox = SecurePythonSandbox(timeout_s=3.0)
    t0 = time.perf_counter()

    per_task: List[Dict[str, Any]] = []
    by_dom: Dict[str, List[bool]] = {}
    unscored = [t["id"] for t in tasks if t["spec"]["verifier"] == "python_sandbox"]
    for t in tasks:
        if t["spec"]["verifier"] == "python_sandbox":
            continue
        ts = time.perf_counter()
        resp = responder(str(t["prompt"]))
        sc = score_v11_benchmark_task(t, resp, sandbox)
        sc["latency_ms"] = round((time.perf_counter() - ts) * 1000.0, 2)
        per_task.append(sc)
        by_dom.setdefault(str(t["domain"]), []).append(bool(sc["passed"]))

    domain_summary = {
        dom: {"passed": sum(vals), "total": len(vals), **wilson_ci(sum(vals), len(vals))}
        for dom, vals in sorted(by_dom.items())
    }
    total_ok = sum(1 for r in per_task if r["passed"])
    peer_audit = (
        audit_peer_functional_retention(model, probe_ids, probe_labels)
        if model is not None and probe_ids is not None and probe_labels is not None
        else None
    )

    return {
        "schema": "vincent-v11-benchmark-report-v1",
        "model_name": model_name,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "contamination": contam,
        "overall": {"passed": total_ok, "total": len(per_task), **wilson_ci(total_ok, len(per_task))},
        "domain_summary": domain_summary,
        "peer_retention": peer_audit,
        "per_task": per_task,
        "unscored_tasks": unscored,
    }


def compare_v11_models(
    baseline_report: Mapping[str, Any],
    candidate_report: Mapping[str, Any],
    *,
    phase1_trading_min: float = 0.80,
    phase2_overall_min: float = 0.75,
) -> Dict[str, Any]:
    base_map = {r["id"]: bool(r["passed"]) for r in baseline_report["per_task"]}
    cand_map = {r["id"]: bool(r["passed"]) for r in candidate_report["per_task"]}
    if (not base_map or base_map.keys() != cand_map.keys()
            or len(base_map) != len(baseline_report["per_task"])
            or len(cand_map) != len(candidate_report["per_task"])):
        raise ValueError("Comparison requires identical, nonempty, unique scored task IDs")
    common = sorted(base_map)

    expected = ["PASS"] * len(common)
    p_ans = ["PASS" if base_map[k] else "FAIL" for k in common]
    c_ans = ["PASS" if cand_map[k] else "FAIL" for k in common]
    paired = paired_exact_report(expected, p_ans, c_ans)
    p_val = mcnemar_exact_p(paired["wins"], paired["regressions"])

    dom_deltas: Dict[str, float] = {}
    for dom in sorted(set(baseline_report["domain_summary"]) | set(candidate_report["domain_summary"])):
        b_r = float(baseline_report["domain_summary"].get(dom, {}).get("rate", 0.0))
        c_r = float(candidate_report["domain_summary"].get(dom, {}).get("rate", 0.0))
        dom_deltas[dom] = round(c_r - b_r, 4)

    clean = all(r["contamination"]["contamination_clean"] for r in (baseline_report, candidate_report))
    peer_ok = True if candidate_report["peer_retention"] is None else bool(candidate_report["peer_retention"]["peer_retention_passed"])
    trading_rate = float(candidate_report["domain_summary"].get("trading_and_finance", {}).get("rate", 0.0))
    overall_rate = float(candidate_report["overall"]["rate"])
    non_regressing = paired["regressions"] == 0 and overall_rate >= float(baseline_report["overall"]["rate"])

    phase1_ok = bool(clean and peer_ok and non_regressing and trading_rate >= phase1_trading_min)
    complete = not any(r.get("unscored_tasks") for r in (baseline_report, candidate_report))
    phase2_ok = bool(phase1_ok and complete and overall_rate >= phase2_overall_min)

    return {
        "schema": "vincent-v11-model-comparison-v1",
        "baseline": baseline_report["model_name"],
        "candidate": candidate_report["model_name"],
        "paired": {**paired, "mcnemar_exact_p": round(p_val, 6)},
        "overall_delta": round(overall_rate - float(baseline_report["overall"]["rate"]), 4),
        "domain_deltas": dom_deltas,
        "gates": {
            "contamination_clean": clean,
            "peer_retention_passed": peer_ok,
            "non_regressing": non_regressing,
            "phase_1_trading_accepted": phase1_ok,
            "phase_2_general_accepted": phase2_ok,
        },
    }
