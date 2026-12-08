"""Integration surface: knowledge tools for vincent.engine and objective verifiers for RLVR rewards.

Engine tools use the same `<tool:NAME>ARG</tool>` convention as `vincent.engine.reasoning.run_tool_calls`; since the
shared TOOLS dict is not edited by this workstream, `run_all_tool_calls` handles both the engine's tools and these.
Verifiers return `vincent.verifiers.VerifyResult` so they plug into `verifiers.verify`-style dispatch and RLVR rewards.
"""
from __future__ import annotations

import json
from typing import Any, Callable, Dict, Optional

from ..verifiers import VerifyResult, extract_final_answer, extract_strict_answer, verify_yesno
from . import citations, consistency, logic, mathsolve, neurosym, units
from .datalog import Datalog


def _sat(arg: str) -> str:
    m = logic.satisfiable([s for s in arg.split(";") if s.strip()])
    return "UNSAT" if m is None else "SAT " + json.dumps(m, sort_keys=True)


def _entails(arg: str) -> str:
    kb, q = arg.split("|-", 1)
    return str(logic.entails([s for s in kb.split(";") if s.strip()], q))


def _solve(arg: str) -> str:
    eqs = [e for e in arg.split(";") if e.strip()]
    if len(eqs) == 1 and "=" in eqs[0]:
        return str(mathsolve.solve_equation(eqs[0]))
    return str(mathsolve.solve_system(eqs))


def _units(arg: str) -> str:
    """'36 km/h -> m/s'"""
    q, dst = arg.split("->")
    v = units.parse_quantity(q).to(dst.strip())
    return f"{float(v):.10g} {dst.strip()}"


def _dimcheck(arg: str) -> str:
    """'F = m*a | F:N, m:kg, a:m/s^2'"""
    f, spec = arg.split("|", 1)
    u = dict(kv.split(":", 1) for kv in (x.strip() for x in spec.split(",")) if kv)
    r = units.check_formula(f, {k.strip(): v.strip() for k, v in u.items()})
    return "consistent" if r.ok else "INCONSISTENT: " + "; ".join(r.issues)


def _datalog(arg: str) -> str:
    """'<program> ?- <query atom>'"""
    prog, q = arg.split("?-", 1)
    return json.dumps(Datalog(prog).query(q.strip().rstrip(".")), default=str)


KNOWLEDGE_TOOLS: Dict[str, Callable[[str], str]] = {
    "sat": _sat, "entails": _entails, "solve": _solve, "simplify": lambda s: str(mathsolve.simplify(s)),
    "diff": lambda s: str(mathsolve.derivative(s)), "integrate": lambda s: str(mathsolve.integral(s)),
    "units": _units, "dimcheck": _dimcheck, "datalog": _datalog,
    "syllogism": lambda s: str(neurosym.judge_argument(s)),
    "consistency": lambda s: json.dumps([c.__dict__ for c in consistency.check_consistency(
        [x for x in s.split("\n") if x.strip()]).conflicts]),
}


def run_all_tool_calls(text: str) -> Optional[str]:
    """Execute `<tool:NAME>ARG</tool>` calls for the engine's tools plus KNOWLEDGE_TOOLS."""
    import re
    from ..engine.reasoning import TOOLS
    outs = []
    for name, arg in re.findall(r"<tool:(\w+)>(.*?)</tool>", text, re.S):
        fn = KNOWLEDGE_TOOLS.get(name) or TOOLS.get(name)
        if fn is None:
            continue
        try:
            outs.append(f"[{name}] {fn(arg)}")
        except Exception as e:  # noqa: BLE001 - tool errors are reported to the model, never raised
            outs.append(f"[{name}] ERROR {type(e).__name__}: {str(e)[:120]}")
    return "\n".join(outs) or None


# ------------------------------------------------------------------ RLVR / engine verifiers
def verify_knowledge(kind: str, output: str, task: Dict[str, Any]) -> VerifyResult:
    """kind: math_task {kind, expr, var} | word_problem {text} | syllogism {text} (gold derived symbolically) |
    citation {claim, passage, label?} | consistency {statements} | dimension {formula, units}.
    For word_problem / syllogism the gold answer is computed by the symbolic pipeline, so no label is needed; an
    unparsable task yields ok=False with detail 'abstain' (callers may treat it as no-reward / skip)."""
    try:
        if kind == "math_task":
            ans = extract_strict_answer(output)       # reward use: one explicitly marked, unhedged answer
            if ans is None:
                return VerifyResult(False, 0.0, "no single marked final answer")
            t = mathsolve.MathTask(task["kind"], task["expr"], task.get("var", "x"))
            return VerifyResult(mathsolve.check_answer(t, ans), detail=f"pred={ans}")
        if kind == "word_problem":
            v = neurosym.verify_answer(task["text"], output)
            if v.correct is None:
                return VerifyResult(False, 0.0, "abstain", {"abstain": True})
            return VerifyResult(v.correct, detail=f"pred={v.predicted} gold={v.gold}")
        if kind == "syllogism":
            lab = neurosym.judge_argument(task["text"])
            if lab is None:
                return VerifyResult(False, 0.0, "abstain", {"abstain": True})
            return verify_yesno(output, "yes" if lab == "valid" else "no")
        if kind == "citation":
            pred = citations.check_support(task["claim"], task["passage"]).label
            ans = (extract_final_answer(output) or output).strip().lower()
            return VerifyResult(pred in ans, detail=f"symbolic={pred}")
        if kind == "consistency":
            rep = consistency.check_consistency(task["statements"])
            ans = (extract_final_answer(output) or output).lower()
            said_incons = "inconsistent" in ans or "contradict" in ans
            return VerifyResult(said_incons == (not rep.consistent), detail=f"symbolic_consistent={rep.consistent}")
        if kind == "dimension":
            r = units.check_formula(task["formula"], task["units"])
            ans = (extract_final_answer(output) or output).lower()
            said_ok = not ("inconsistent" in ans or "not consistent" in ans or ans.startswith("no"))
            return VerifyResult(said_ok == r.ok, detail="; ".join(r.issues))
    except (KeyError, ValueError, units.DimensionError) as e:
        return VerifyResult(False, 0.0, f"error: {e}")
    raise ValueError(f"unknown kind {kind}")
