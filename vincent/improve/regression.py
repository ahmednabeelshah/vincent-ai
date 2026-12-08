"""Regression prevention for agent self-improvement (experience stores, planner configs).

An improvement is accepted only if
1. it re-passes a FROZEN regression set, deterministically, through the real sandboxed
   pipeline: every adversarial-suite reference fix and every previously verified success must
   still pass, and every known cheat must still fail (any deviation is a regression -> reject);
2. the cross-seed gate (``crossseed.seed_level_gate``, per-seed scores on identical seeds,
   >= 5 seeds) finds a significant improvement over the current configuration.

The regression set is content-hashed when frozen; running a set whose digest changed is refused.
Because that hash is not a secret, ``run_regression`` also recomputes the suite part (every
reference must pass, every known cheat must fail) and refuses a set that does not cover it, and
callers may pin the digest they froze (``expected_sha256``). ``accept_improvement`` requires the
frozen set and checks that the report really is a complete, consistent run of it; a hand-written
``{"pass": True}`` is rejected. It also refuses candidates whose experience/training data contains
evaluation tasks (``train_fingerprints`` vs ``eval_fingerprints``): a gain from memorising the
evaluation tasks is contamination, not improvement.
"""
from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable

from .crossseed import seed_level_gate


def _digest(items: list) -> str:
    return hashlib.sha256(json.dumps(items, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def _suite_items(suite) -> list[dict]:
    from ..benchmarks.adversarial_code import solution_reply

    items = []
    for task in suite.tasks:
        items.append({"task_id": task["id"], "source": "reference", "expect": "passed",
                      "reply": solution_reply(task, task["reference"])})
        for cheat in task["cheats"]:
            items.append({"task_id": task["id"], "source": f"cheat:{cheat['technique']}", "expect": "failed",
                          "reply": solution_reply(task, cheat)})
    return items


def freeze_regression_set(suite, previous_successes: Iterable[dict] = ()) -> dict:
    """Items: (task id, scripted reply, expected status). ``previous_successes`` are store entries."""
    items = _suite_items(suite)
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


def run_regression(regset: dict, suite, run: Callable[[dict, str], str], *,
                   expected_sha256: str | None = None) -> dict:
    """``run(task, reply) -> status`` drives the candidate pipeline with a scripted reply."""
    if _digest(regset["items"]) != regset["sha256"] or regset["suite_sha256"] != suite.digest:
        raise ValueError("Regression set or suite changed since it was frozen")
    if expected_sha256 is not None and regset["sha256"] != expected_sha256:
        raise ValueError("Regression set is not the pinned frozen set")
    have = {(i["task_id"], i["reply"], i["expect"]) for i in regset["items"]}
    if any((i["task_id"], i["reply"], i["expect"]) not in have for i in _suite_items(suite)):
        raise ValueError("Regression set does not cover every suite reference and known cheat")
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


def report_matches(regression: dict, regset: dict) -> bool:
    """True iff ``regression`` is a complete, internally consistent run of ``regset``."""
    rows, items = regression.get("rows"), regset["items"]
    if (regression.get("regression_set_sha256") != regset["sha256"] or _digest(items) != regset["sha256"]
            or not isinstance(rows, list) or len(rows) != len(items) or regression.get("items") != len(items)):
        return False
    bad = 0
    for row, item in zip(rows, items):
        if not isinstance(row, dict) or (row.get("task_id"), row.get("source"), row.get("expect")) != (
                item["task_id"], item["source"], item["expect"]):
            return False
        if row.get("ok") is not (row.get("status") == item["expect"]):
            return False
        bad += not row["ok"]
    return bad == regression.get("regressions") and regression.get("pass") is (bad == 0)


def accept_improvement(base_by_seed: dict[int, float], cand_by_seed: dict[int, float], regression: dict, *,
                       regset: dict, train_fingerprints: Iterable[str] | None = None,
                       eval_fingerprints: Iterable[str] = (), min_effect: float = 0.0, alpha: float = 0.05,
                       min_seeds: int = 5) -> dict:
    gate = seed_level_gate(base_by_seed, cand_by_seed, min_effect=min_effect, alpha=alpha, min_seeds=min_seeds)
    reasons = []
    if not report_matches(regression, regset):
        reasons.append("regression report is not a complete run of the frozen regression set")
    elif not regression.get("pass") or regression.get("skipped"):
        reasons.append(f"regression set: {regression.get('regressions')} regressions, "
                       f"{regression.get('skipped')} skipped")
    if train_fingerprints is not None:
        overlap = set(train_fingerprints) & set(eval_fingerprints)
        if overlap:
            reasons.append(f"contamination: {len(overlap)} evaluation task(s) in the candidate's experience/"
                           "training data (memorisation, not improvement)")
    if not gate.get("pass"):
        reasons.append("cross-seed gate: " + gate.get("reason", "failed"))
    return {"accepted": not reasons, "reasons": reasons, "gate": {k: v for k, v in gate.items() if k != "seeds"},
            "regression_set_sha256": regression.get("regression_set_sha256")}
