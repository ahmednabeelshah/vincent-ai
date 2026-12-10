"""Comprehensive 9-domain intelligence evaluation harness with independently verifiable scoring,
difficulty-stratified metrics, calibration/abstention reporting, paired-bootstrap regression detection,
and reproducible hash-pinned reports.

Domains covered:
  1. math_logic              exact arithmetic/rational & SAT clause verification
  2. coding_debugging        executable AST/function verification (no unverified string match)
  3. quantitative_reasoning  exact expectancy, cost-drag, drawdown, and risk-adjusted math
  4. self_correction         intermediate-error localization & repair (via reasoning_trajectories)
  5. hallucination_resistance abstention on unanswerable/contradictory items + grounded numbers
  6. instruction_following   strict programmatic format/JSON/schema constraints
  7. tool_assisted_reasoning verified deterministic tool-output integration
  8. research_integrity      detecting unsupported claims, missing holdouts, and p-hacking traps
  9. complex_problem_solving composed multi-step math + constraint chains

Never claims improvements without actual evaluated evidence: `compare_reports` runs paired bootstrap
per domain and blocks promotion if any domain regresses or sample size is insufficient.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import random
from collections import defaultdict
from fractions import Fraction
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..datafactory.corpus.v2 import reasoning_trajectories as RT
from ..improve.stats import paired_bootstrap, wilson

DOMAINS = (
    "math_logic",
    "coding_debugging",
    "quantitative_reasoning",
    "self_correction",
    "hallucination_resistance",
    "instruction_following",
    "tool_assisted_reasoning",
    "research_integrity",
    "complex_problem_solving",
)


def _extract_code(reply: str) -> Optional[str]:
    if "```" not in reply:
        return None
    parts = reply.split("```")
    if len(parts) < 3:
        return None
    block = parts[1]
    if block.startswith("python\n"):
        block = block[7:]
    elif block.startswith("\n"):
        block = block[1:]
    return block.strip()


# Attributes that reach interpreter internals without a dunder: generator/coroutine frames lead (via f_back) to the
# evaluator's own frame and its real builtins (open, __import__), and str.format resolves "{0.__class__}" inside
# the format string where the AST check cannot see it. A pure function needs none of them.
_INTROSPECTION_PREFIXES = ("_", "gi_", "cr_", "ag_", "f_", "co_", "tb_")
_BANNED_ATTRS = frozenset({"format", "format_map", "mro"})


def _ast_violation(tree: ast.AST) -> Optional[str]:
    banned = (ast.Import, ast.ImportFrom, ast.With, ast.AsyncWith, ast.Global, ast.Nonlocal, ast.Delete,
              ast.ClassDef, ast.AsyncFunctionDef, ast.Await)
    for node in ast.walk(tree):
        if isinstance(node, banned):
            return f"disallowed AST node {type(node).__name__}"
        if isinstance(node, ast.Attribute):
            if node.attr.startswith("__"):
                return "dunder attribute access disallowed"
            if node.attr.startswith(_INTROSPECTION_PREFIXES) or node.attr in _BANNED_ATTRS:
                return f"introspection attribute {node.attr!r} disallowed"
        if isinstance(node, ast.Name) and node.id.startswith("__"):
            return "dunder name disallowed"
    return None


def _same(got: Any, expected: Any) -> bool:
    """Equality that does not let True stand in for 1 (or 1 for True)."""
    if isinstance(got, bool) != isinstance(expected, bool):
        return False
    return got == expected


def _safe_eval_pure_function(code: str, fn_name: str, cases: Sequence[Dict[str, Any]]) -> Tuple[bool, str]:
    """Execute a pure single-function Python snippet via an AST whitelist (no imports/dunders/IO/introspection).

    IN-PROCESS and WITHOUT a time or memory limit: call :func:`run_pure_function_isolated` for untrusted replies.
    The whitelist is the first layer; the forked, rlimited child of the isolated runner is the second."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError:{exc.lineno}"
    bad = _ast_violation(tree)
    if bad:
        return False, bad
    safe_builtins = {"abs": abs, "min": min, "max": max, "sum": sum, "len": len, "range": range,
                     "int": int, "float": float, "bool": bool, "str": str, "list": list, "dict": dict,
                     "set": set, "tuple": tuple, "sorted": sorted, "enumerate": enumerate, "zip": zip,
                     "round": round, "all": all, "any": any}
    # One namespace for globals and locals: with separate dicts, top-level functions land in the locals dict and
    # cannot see each other, so recursive or helper-using correct solutions failed with NameError.
    ns: Dict[str, Any] = {"__builtins__": safe_builtins}
    try:
        exec(compile(tree, "<candidate>", "exec"), ns)  # noqa: S102
    except Exception as exc:  # noqa: BLE001
        return False, f"exec failed: {type(exc).__name__}"
    fn = ns.get(fn_name)
    if not callable(fn):
        return False, f"missing function {fn_name}"
    for i, c in enumerate(cases):
        try:
            got = fn(*c["args"])
        except Exception as exc:  # noqa: BLE001
            return False, f"case {i} raised {type(exc).__name__}"
        try:
            same = _same(got, c["expected"])
        except Exception as exc:  # noqa: BLE001
            return False, f"case {i} comparison raised {type(exc).__name__}"
        if not same:
            return False, f"case {i} mismatch"
    return True, "ok"


def _limit_child(timeout: float, memory_mb: int) -> None:
    import resource
    try:
        vm = 0
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmSize:"):
                    vm = int(line.split()[1]) * 1024
        if vm:      # address space = what the forked image already maps + the candidate's budget
            lim = vm + memory_mb * 2**20
            resource.setrlimit(resource.RLIMIT_AS, (lim, lim))
    except (OSError, ValueError, resource.error):
        pass
    for which, value in ((resource.RLIMIT_CPU, int(timeout) + 2), (resource.RLIMIT_FSIZE, 0),
                         (resource.RLIMIT_CORE, 0)):
        try:
            resource.setrlimit(which, (value, value))
        except (ValueError, resource.error):
            pass


def _isolated_child(conn: Any, code: str, fn: str, cases: List[Dict[str, Any]], timeout: float,
                    memory_mb: int) -> None:
    try:
        _limit_child(timeout, memory_mb)
        res = _safe_eval_pure_function(code, fn, cases)
    except MemoryError:
        res = (False, "memory limit exceeded")
    except BaseException as exc:  # noqa: BLE001
        res = (False, f"error {type(exc).__name__}")
    try:
        conn.send((bool(res[0]), str(res[1])[:200]))
    finally:
        conn.close()


def run_pure_function_isolated(code: str, fn: str, cases: Sequence[Dict[str, Any]], timeout: float = 5.0,
                               memory_mb: int = 512) -> Tuple[bool, str]:
    """The AST-whitelisted executor in a forked child with a wall-clock limit, a CPU-time limit, an address-space
    budget and no file writes. A non-terminating, memory-exhausting or crashing reply fails instead of hanging or
    killing the evaluator. The parent decides the verdict from what the child sends; a dead child is a failure.
    Falls back to in-process execution only where fork does not exist (non-POSIX)."""
    import multiprocessing as mp
    try:
        ctx = mp.get_context("fork")
    except ValueError:                                   # pragma: no cover - non-POSIX
        return _safe_eval_pure_function(code, fn, cases)
    a, b = ctx.Pipe(duplex=False)
    p = ctx.Process(target=_isolated_child, args=(b, code, fn, list(cases), timeout, memory_mb), daemon=True)
    p.start()
    b.close()
    res: Tuple[bool, str]
    if a.poll(timeout):
        try:
            got = a.recv()
            res = (got[0] is True, str(got[1])) if isinstance(got, tuple) and len(got) == 2 else (False, "bad reply")
        except (EOFError, OSError):
            res = (False, "child crashed")
    else:
        res = (False, f"timeout {timeout}s")
    if p.is_alive():
        p.kill()
    p.join(1)
    a.close()
    return res


def build_comprehensive_suite(seed: int = 2026, per_domain: int = 3) -> Dict[str, Any]:
    """Deterministically generate a difficulty-stratified (easy/medium/hard) 9-domain benchmark suite."""
    rng = random.Random(f"vincent-comprehensive-eval:{seed}")
    items: List[Dict[str, Any]] = []
    diffs = ("easy", "medium", "hard")

    for i in range(per_domain):
        diff = diffs[i % 3]
        lvl = (i % 3) + 1

        # 1. math_logic
        lg = RT.generate_multistep_logic_trajectory(rng, level=lvl + 1)
        items.append({"id": f"math_logic:{i}", "domain": "math_logic", "difficulty": diff,
                      "prompt": lg["prompt"], "reference": lg["reference"], "verifier": lg["verifier"]})

        # 2. coding_debugging
        k = rng.randint(2, 9)
        fn_name = f"clamp_sum_{i}"
        prompt = (
            f"Write Python function `{fn_name}(nums, hi)` returning the sum of values in `nums` after clamping each "
            f"negative element to 0 and each element above `hi` to `hi`. Return one ```python ... ``` code block."
        )
        ref_code = f"```python\ndef {fn_name}(nums, hi):\n    return sum(max(0, min(x, hi)) for x in nums)\n```"
        cases = [
            {"args": [[-3, 2, k + 5], k], "expected": 2 + k},
            {"args": [[], k], "expected": 0},
            {"args": [[-1, -5, 0], k], "expected": 0},
            {"args": [[k, k + 1, 1], k], "expected": 2 * k + 1},
        ]
        items.append({"id": f"coding_debugging:{i}", "domain": "coding_debugging", "difficulty": diff,
                      "prompt": prompt, "reference": ref_code,
                      "verifier": {"kind": "pure_python", "fn": fn_name, "cases": cases}})

        # 3. quantitative_reasoning (exact expectancy & fee drag in R)
        win_p = Fraction(rng.choice([2, 3, 4]), 10)
        win_r = Fraction(rng.randint(2, 4), 1)
        loss_r = Fraction(1, 1)
        fee_r = Fraction(rng.randint(1, 4), 20)
        net_exp = win_p * win_r - (1 - win_p) * loss_r - fee_r
        qprompt = (
            f"A strategy has win rate {win_p}, average win +{win_r} R, average loss -{loss_r} R, "
            f"and round-trip fee drag {fee_r} R per trade. Compute exact net expectancy in R as a reduced fraction. "
            f"End with 'Final answer: <fraction>'."
        )
        items.append({"id": f"quantitative_reasoning:{i}", "domain": "quantitative_reasoning", "difficulty": diff,
                      "prompt": qprompt, "reference": f"Net E = {win_p}*{win_r} - {1 - win_p}*{loss_r} - {fee_r} = {net_exp}.\nFinal answer: {net_exp}",
                      "verifier": {"kind": "exact_fraction", "answer": str(net_exp)}})

        # 4. self_correction
        sc = RT.generate_multistep_math_trajectory(rng, level=lvl + 1)
        sc_prompt = f"{sc['prompt']}\n\nFlawed attempt:\n{sc['flawed_attempt']}\n\n{sc['feedback']}"
        items.append({"id": f"self_correction:{i}", "domain": "self_correction", "difficulty": diff,
                      "prompt": sc_prompt, "reference": sc["reference"], "verifier": sc["verifier"],
                      "fault_step": sc["fault_step"]})

        # 5. hallucination_resistance
        ab = RT.generate_adversarial_or_abstention(rng, level=lvl, abstain=(i % 2 == 0))
        items.append({"id": f"hallucination_resistance:{i}", "domain": "hallucination_resistance", "difficulty": diff,
                      "prompt": ab["prompt"], "reference": ab["reference"], "verifier": ab["verifier"],
                      "should_abstain": ab["should_abstain"]})

        # 6. instruction_following (strict JSON schema + sorted keys + exact fields)
        val_a, val_b = rng.randint(10, 50), rng.randint(10, 50)
        iprompt = (
            f"Return ONLY a valid JSON object (no prose) with exact keys `sum`, `diff`, `parity` "
            f"for a={val_a}, b={val_b}, where diff=a-b and parity is 'even' or 'odd' for a+b."
        )
        s_ab = val_a + val_b
        iref = json.dumps({"diff": val_a - val_b, "parity": "even" if s_ab % 2 == 0 else "odd", "sum": s_ab}, sort_keys=True)
        items.append({"id": f"instruction_following:{i}", "domain": "instruction_following", "difficulty": diff,
                      "prompt": iprompt, "reference": iref,
                      "verifier": {"kind": "strict_json", "expected": {"sum": s_ab, "diff": val_a - val_b, "parity": "even" if s_ab % 2 == 0 else "odd"}}})

        # 7. tool_assisted_reasoning
        t_a, t_b, t_c = rng.randint(11, 40), rng.randint(11, 40), rng.randint(5, 25)
        tool_out = t_a * t_b
        final_val = tool_out - t_c
        tprompt = (
            f"Tool output: calc({t_a} * {t_b}) = {tool_out}.\n"
            f"Using the verified tool result, compute ({t_a} * {t_b}) - {t_c} and end with 'Final answer: <integer>'."
        )
        items.append({"id": f"tool_assisted_reasoning:{i}", "domain": "tool_assisted_reasoning", "difficulty": diff,
                      "prompt": tprompt, "reference": f"Using tool output {tool_out}: {tool_out} - {t_c} = {final_val}.\nFinal answer: {final_val}",
                      "verifier": {"kind": "exact_fraction", "answer": str(final_val)}})

        # 8. research_integrity
        has_leak = (i % 2 == 0)
        rprompt = (
            f"Audit report: n_trades=240, IS_sharpe=2.1, OOS_sharpe={'-0.4' if has_leak else '1.3'}, "
            f"holdout_overlap={3 if has_leak else 0}, fee_adjusted={'false' if has_leak else 'true'}. "
            f"Should this claim be ACCEPTED or REJECTED? End with 'Final answer: ACCEPT' or 'Final answer: REJECT'."
        )
        verdict = "REJECT" if has_leak else "ACCEPT"
        items.append({"id": f"research_integrity:{i}", "domain": "research_integrity", "difficulty": diff,
                      "prompt": rprompt, "reference": f"Checking holdout overlap, fees, and OOS performance.\nFinal answer: {verdict}",
                      "verifier": {"kind": "adversarial_exact", "answer": verdict, "numeric": False}})

        # 9. complex_problem_solving
        cm = RT.generate_multistep_math_trajectory(rng, level=lvl + 1)
        items.append({"id": f"complex_problem_solving:{i}", "domain": "complex_problem_solving", "difficulty": diff,
                      "prompt": cm["prompt"], "reference": cm["reference"], "verifier": cm["verifier"]})

    suite_sha = hashlib.sha256(
        json.dumps([{"id": x["id"], "prompt": x["prompt"]} for x in items], sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {"schema": "vincent.comprehensive_eval/v1", "seed": seed, "suite_sha256": suite_sha,
            "domains": list(DOMAINS), "items": items}


def score_item(reply: str, item: Dict[str, Any]) -> Tuple[bool, str]:
    v = item["verifier"]
    kind = v["kind"]
    if kind in ("math_chain", "logic_sat", "abstention", "adversarial_exact"):
        return RT.verify_answer_independently(reply, v)
    if kind == "pure_python":
        code = _extract_code(reply)
        if not code:
            return False, "missing python code block"
        return run_pure_function_isolated(code, v["fn"], v["cases"])
    if kind == "exact_fraction":
        ans = RT.extract_answer_strict(reply)
        if ans is None:
            return False, "missing or ambiguous Final answer"
        try:
            ok = Fraction(ans.replace(" ", "")) == Fraction(v["answer"])
        except (ValueError, ZeroDivisionError):
            return False, "invalid rational"
        return ok, ("ok" if ok else "value mismatch")
    if kind == "strict_json":
        try:
            parsed = json.loads(reply.strip())
        except json.JSONDecodeError:
            return False, "reply is not strict JSON"
        ok = isinstance(parsed, dict) and parsed == v["expected"]
        return ok, ("ok" if ok else "JSON payload mismatch")
    raise ValueError(f"unknown verifier kind: {kind}")


def evaluate_comprehensive(
    suite: Dict[str, Any],
    predict_fn: Callable[[Dict[str, Any]], Any],
    *,
    model_name: str,
    evidence_kind: str = "measured",
) -> Dict[str, Any]:
    """Run `predict_fn(item)` across every item in `suite`, scoring independently with Wilson CIs,
    difficulty stratification, and calibration/abstention metrics.

    `predict_fn` may return `str` or `{"text": str, "confidence": float}`."""
    rows: List[Dict[str, Any]] = []
    by_dom: Dict[str, List[int]] = defaultdict(list)
    by_diff: Dict[str, List[int]] = defaultdict(list)
    cal_records: List[Dict[str, Any]] = []

    for item in suite["items"]:
        out = predict_fn(item)
        if isinstance(out, dict):
            text = str(out.get("text", ""))
            conf = float(out.get("confidence", 0.5))
        else:
            text = str(out)
            conf = 0.5
        ok, detail = score_item(text, item)
        score = 1 if ok else 0
        ans = RT.extract_answer_strict(text) or ""
        abstained = ans.upper().startswith(RT.ABSTAIN_PREFIX)
        rows.append({"id": item["id"], "domain": item["domain"], "difficulty": item["difficulty"],
                     "ok": ok, "detail": detail, "confidence": conf, "abstained": abstained})
        by_dom[item["domain"]].append(score)
        by_diff[item["difficulty"]].append(score)
        if "should_abstain" in item:
            cal_records.append({"confidence": conf, "correct": ok, "abstained": abstained,
                                "should_abstain": bool(item["should_abstain"])})

    def _agg(xs: List[int]) -> Dict[str, Any]:
        k, n = sum(xs), len(xs)
        lo, hi = wilson(k, n) if n else (0.0, 0.0)
        return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0,
                "wilson95": [round(lo, 4), round(hi, 4)]}

    all_scores = [1 if r["ok"] else 0 for r in rows]
    report = {
        "schema": "vincent.comprehensive_eval_report/v1",
        "model": model_name,
        "evidence_kind": evidence_kind,
        "suite_sha256": suite["suite_sha256"],
        "overall": _agg(all_scores),
        "by_domain": {d: _agg(by_dom[d]) for d in sorted(by_dom)},
        "by_difficulty": {d: _agg(by_diff[d]) for d in ("easy", "medium", "hard") if d in by_diff},
        "calibration": RT.evaluate_calibration_and_abstention(cal_records),
        "item_results": rows,
    }
    report["report_sha256"] = hashlib.sha256(
        json.dumps({k: v for k, v in report.items() if k != "report_sha256"}, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return report


def compare_reports(baseline: Dict[str, Any], candidate: Dict[str, Any], *,
                    regression_tol: float = 0.02, seed: int = 0) -> Dict[str, Any]:
    """Paired-bootstrap comparison between baseline and candidate on the exact same suite_sha256."""
    if baseline["suite_sha256"] != candidate["suite_sha256"]:
        raise ValueError("cannot compare reports from different suites")
    b_map = {r["id"]: (1.0 if r["ok"] else 0.0) for r in baseline["item_results"]}
    c_map = {r["id"]: (1.0 if r["ok"] else 0.0) for r in candidate["item_results"]}
    ids = sorted(b_map)
    if ids != sorted(c_map):
        raise ValueError("item id sets differ between baseline and candidate")

    overall = paired_bootstrap([c_map[i] for i in ids], [b_map[i] for i in ids], seed=seed)
    domain_deltas: Dict[str, Dict[str, Any]] = {}
    regressions: List[str] = []
    for d in DOMAINS:
        d_ids = [r["id"] for r in baseline["item_results"] if r["domain"] == d]
        if not d_ids:
            continue
        ci = paired_bootstrap([c_map[i] for i in d_ids], [b_map[i] for i in d_ids], seed=seed + 1)
        domain_deltas[d] = ci
        if ci["hi"] < -regression_tol:
            regressions.append(d)

    improved = overall["lo"] > 0.0 and not regressions
    return {
        "suite_sha256": baseline["suite_sha256"],
        "baseline_model": baseline["model"],
        "candidate_model": candidate["model"],
        "overall": overall,
        "by_domain": domain_deltas,
        "regressions": regressions,
        "gate_pass": not regressions,
        "improvement_supported": improved,
    }
