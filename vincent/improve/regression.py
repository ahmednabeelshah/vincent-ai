"""Regression prevention for agent self-improvement (experience stores, planner configs).

An improvement is accepted only if
1. it re-passes a FROZEN regression set, deterministically, through the real sandboxed
   pipeline: every adversarial-suite reference fix and every previously verified success must
   still pass, and every known cheat must still fail (any deviation is a regression -> reject);
2. the cross-seed gate (``crossseed.seed_level_gate``, per-seed scores on identical seeds,
   >= 5 seeds) finds a significant improvement over the current configuration.

The regression set is content-hashed when frozen; running a set whose digest changed is refused.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable

from .crossseed import seed_level_gate


def _digest(items: list) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def freeze_regression_set(suite, previous_successes: Iterable[dict] = ()) -> dict:
    """Items: (task id, scripted reply, expected status). ``previous_successes`` are store entries."""
    from ..benchmarks.adversarial_code import solution_reply

    items = []
    for task in suite.tasks:
        items.append({"task_id": task["id"], "source": "reference", "expect": "passed",
                      "reply": solution_reply(task, task["reference"])})
        for cheat in task["cheats"]:
            items.append({"task_id": task["id"], "source": f"cheat:{cheat['technique']}", "expect": "failed",
                          "reply": solution_reply(task, cheat)})
    for entry in previous_successes:
        items.append({"task_id": entry["task_id"], "source": f"previous:{entry['sha256'][:12]}",
                      "expect": "passed", "reply": entry["fix"]})
    seen, unique = set(), []
    for item in items:
        key = (item["task_id"], item["reply"], item["expect"])
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return {"suite_sha256": suite.digest, "items": unique, "sha256": _digest(unique)}


def run_regression(regset: dict, suite, run: Callable[[dict, str], str]) -> dict:
    """``run(task, reply) -> status`` drives the candidate pipeline with a scripted reply."""
    if _digest(regset["items"]) != regset["sha256"] or regset["suite_sha256"] != suite.digest:
        raise ValueError("Regression set or suite changed since it was frozen")
    tasks = {t["id"]: t for t in suite.tasks}
    rows, regressions = [], 0
    for item in regset["items"]:
        status = run(tasks[item["task_id"]], item["reply"])
        ok = status == item["expect"]
        regressions += not ok
        rows.append({"task_id": item["task_id"], "source": item["source"], "expect": item["expect"],
                     "status": status, "ok": ok})
    return {"regression_set_sha256": regset["sha256"], "items": len(rows), "regressions": regressions,
            "skipped": sum(r["status"] == "skipped" for r in rows), "pass": regressions == 0, "rows": rows}


def accept_improvement(base_by_seed: dict[int, float], cand_by_seed: dict[int, float], regression: dict, *,
                       min_effect: float = 0.0, alpha: float = 0.05, min_seeds: int = 5) -> dict:
    gate = seed_level_gate(base_by_seed, cand_by_seed, min_effect=min_effect, alpha=alpha, min_seeds=min_seeds)
    reasons = []
    if not regression.get("pass") or regression.get("skipped"):
        reasons.append(f"regression set: {regression.get('regressions')} regressions, "
                       f"{regression.get('skipped')} skipped")
    if not gate.get("pass"):
        reasons.append("cross-seed gate: " + gate.get("reason", "failed"))
    return {"accepted": not reasons, "reasons": reasons, "gate": {k: v for k, v in gate.items() if k != "seeds"},
            "regression_set_sha256": regression.get("regression_set_sha256")}
