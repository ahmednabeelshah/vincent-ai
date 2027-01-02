"""Report rendering and the attention rule for the consumer bridge. The batch controller itself runs from the research branch."""
from __future__ import annotations

from typing import Any, Dict

KIND = {"chain": 1, "noise": 2, "fold": 3}
CLASS = {"OK": 0, "SETUP": 1, "RESOURCE": 2, "INTEGRITY": 3, "REVIEW": 4}
VERDICT = {"none": 0, "explained": 1, "not_explained": 2, "inconclusive": 3, "void": 4, "pass": 5, "fail": 6}
HYPOTHESIS = {0: "not_tested", 1: "not_tested", 2: "not_tested", 3: "inconclusive", 4: "void", 5: "supported", 6: "rejected"}


def render(result: Dict[str, Any]) -> str:
    """Compact markdown from the job's flat result. Job success and the scientific outcome are reported separately."""
    names = {v: k for k, v in KIND.items()}
    classes, verdicts = {v: k for k, v in CLASS.items()}, {v: k for k, v in VERDICT.items()}
    lines = [f"units {result.get('units_run', 0)}, halted {result.get('halted')}, noise {verdicts.get(result.get('noise_verdict'), '?')}, "
             f"fold {verdicts.get(result.get('fold_verdict'), '?')}, work remaining {result.get('work_remaining')}, "
             f"folding hypothesis {HYPOTHESIS.get(result.get('fold_verdict'), '?')}", "",
             "| unit | arm | seed | class | step | content | copy | derive | ret_ce | s/step |", "|---|---|---|---|---|---|---|---|---|---|"]
    for i in range(int(result.get("units_run", 0))):
        g = lambda k: result.get(f"u{i}_{k}", "")
        lines.append(f"| {names.get(g('kind'), '?')} | {'control' if g('control') else 'cdr'} | {g('seed')} | {classes.get(g('class'), '?')} | {g('step')} | "
                     f"{g('content_acc')} | {g('copy_acc')} | {g('derive_acc')} | {g('ret_ce')} | {g('step_seconds')} |")
    return "\n".join(lines) + "\n"


def attention(result: Dict[str, Any]) -> int:
    """1 only for a genuine blocker. A failed, void or inconclusive experiment is a result, not a blocker."""
    blocked = result.get("blocked_chain") or result.get("blocked_noise")
    return int(bool(result.get("halted") or (blocked and not result.get("work_remaining"))))
