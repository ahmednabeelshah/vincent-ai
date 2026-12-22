"""Autonomous order of the cumulative learning chains: verify every finished job, then name the next one, or stop. Stdlib only; it submits nothing.

Rules: docs/research_intelligence/NATIVE_CUMULATIVE_CPU_PREREG_20261222.md (with amendment 1). A record is one finished job:
{"arm": "cdr"|"control", "seed": int, "run_id": int, "status": report status, "quota": bool, "metrics": flat numeric report}."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SEGMENT_STEPS, HORIZON = 250, 1500
REGRESSION_DROP, RETENTION_SLACK, CONTENT_DELTA, TEMPLATE_DROP = 0.03, 0.10, 0.03, 0.03
INTEGRITY = ("actual_model", "source_verified", "parent_from_vault", "parent_unchanged", "frozen_unchanged", "marker_unchanged")
COMPARED = ("content_acc", "copy_acc", "derive_acc", "letter_gold", "full_exact", "template_acc", "tf_ce", "ret_ce")


def schedule() -> List[Tuple[str, int, int]]:
    """(arm, seed, step milestone) in execution order: seed 0 pair leads seed 1 pair by one round."""
    out: List[Tuple[str, int, int]] = []
    rounds = HORIZON // SEGMENT_STEPS
    for r in range(1, rounds + 2):
        if r <= rounds:
            out += [(a, 0, SEGMENT_STEPS * r) for a in ("cdr", "control")]
        if r >= 2:
            out += [(a, 1, SEGMENT_STEPS * (r - 1)) for a in ("cdr", "control")]
    return out


def points(metrics: Dict[str, float]) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for k, v in metrics.items():
        head, _, name = k.partition("_")
        if len(head) > 1 and head[0] == "p" and head[1:].isdigit() and name:
            out.setdefault(int(head[1:]), {})[name] = v
    return out


def chain_of(records: List[Dict[str, Any]], arm: str, seed: int) -> List[Dict[str, Any]]:
    return [r for r in records if r["arm"] == arm and r["seed"] == seed]


def verify(record: Dict[str, Any], previous: Optional[Dict[str, Any]]) -> List[str]:
    """Names of failed integrity checks; empty means the segment is verified. `previous` is the verified job before it on the same chain."""
    m, problems = record["metrics"], []
    if not str(record.get("status", "")).endswith("_COMPLETE"):
        problems.append("status")
    if record.get("quota"):
        problems.append("quota")
    problems += [k for k in INTEGRITY if m.get(k) != 1]
    before = previous["metrics"] if previous else None
    if m.get("resumed_from_step") != (before["step"] if before else 0):
        problems.append("resume_step")
    if not m.get("step", -1) >= m.get("resumed_from_step", 0):
        problems.append("step")
    if before:
        old, new = points(before), points(m)
        if any(old[i] != new[i] for i in set(old) & set(new)) or 0 not in new:
            problems.append("history_changed")
    return problems


def regressed(metrics: Dict[str, float]) -> bool:
    p = points(metrics)
    if len(p) < 2:
        return False
    newest = max(p)
    best = max(p[i]["content_acc"] for i in p if i < newest)
    return best - p[newest]["content_acc"] > REGRESSION_DROP or p[newest]["ret_ce"] > p[0]["ret_ce"] + RETENTION_SLACK


def stalled(metrics: Dict[str, float]) -> bool:
    return metrics.get("stalled") == 1


def next_action(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """{"action": "run", arm, seed, expect_step, milestone} or {"action": "stop", reason}. Every record is verified again in order."""
    seen: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for r in records:
        key = (r["arm"], r["seed"])
        problems = verify(r, seen.get(key))
        if problems:
            return {"action": "stop", "reason": "quota" if "quota" in problems else "integrity", "problems": problems, "run_id": r.get("run_id")}
        if regressed(r["metrics"]):
            return {"action": "stop", "reason": "regression", "run_id": r.get("run_id"), "arm": r["arm"], "seed": r["seed"]}
        if r["metrics"].get("steps_this_job") == 0 and not r["metrics"].get("stop"):
            return {"action": "stop", "reason": "no_progress", "run_id": r.get("run_id")}
        seen[key] = r
    for arm, seed, milestone in schedule():
        own = seen.get((arm, seed))
        step = int(own["metrics"]["step"]) if own else 0
        if step >= milestone or (own and stalled(own["metrics"])):
            continue
        lead = seen.get(("cdr", seed))
        if arm == "control" and lead and stalled(lead["metrics"]) and step >= int(lead["metrics"]["step"]):
            continue
        return {"action": "run", "arm": arm, "seed": seed, "expect_step": step, "milestone": milestone}
    return {"action": "stop", "reason": "schedule_complete"}


def compare(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Treatment minus control at the latest common milestone of each seed; the pre registered mechanism decision needs both seeds."""
    seeds: Dict[int, Dict[str, float]] = {}
    for seed in (0, 1):
        by_arm = {}
        for arm in ("cdr", "control"):
            own = chain_of(records, arm, seed)
            if own:
                by_arm[arm] = {int(p["step"]): p for i, p in points(own[-1]["metrics"]).items() if i > 0 and int(p["step"]) % SEGMENT_STEPS == 0}
        common = sorted(set(by_arm.get("cdr", {})) & set(by_arm.get("control", {})))
        if common:
            t, c = by_arm["cdr"][common[-1]], by_arm["control"][common[-1]]
            seeds[seed] = {"step": common[-1], **{k: round(t[k] - c[k], 4) for k in COMPARED}}
    out: Dict[str, Any] = {"seeds": seeds, "replicated": int(len(seeds) == 2)}
    if seeds:
        d = list(seeds.values())
        mean = lambda k: sum(x[k] for x in d) / len(d)
        holds = (mean("content_acc") >= CONTENT_DELTA and all(x["content_acc"] > 0 for x in d) and mean("template_acc") >= -TEMPLATE_DROP
                 and mean("ret_ce") <= RETENTION_SLACK)
        out["mechanism_supported"] = int(holds and len(seeds) == 2)
        out["observed"] = int(holds)
    return out


def load(path: Path) -> List[Dict[str, Any]]:
    path = Path(path)
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []


if __name__ == "__main__":
    rows = load(Path(sys.argv[1]))
    print(json.dumps({"next": next_action(rows), "comparison": compare(rows)}, sort_keys=True))
