"""Benchmark harness: run episodes, aggregate across seeds with t-based 95% CIs, failure taxonomy."""
from __future__ import annotations
import math, random, zlib
from collections import Counter
from .tools import build_registry
from .world import FAULT_LEVELS
from .policies import ReActSource, PlanSource, MultiAgentSource, Noise
from .runtime import Runtime, RunConfig

POLICIES = {"react": ReActSource, "plan_exec": PlanSource, "multi_agent": MultiAgentSource}
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


def run_episode(task, policy, monitoring, recovery, faults="none", seed=0, noise=None, noise_scale=1.0):
    rng = random.Random(zlib.crc32(f"{task.tid}|{policy}|{seed}".encode()))
    reg, log = build_registry(), []
    n = noise or Noise(scale=noise_scale)
    src = POLICIES[policy](task, n, rng, reg, log)
    rt = Runtime(task, reg, src, RunConfig(monitoring=monitoring, recovery=recovery), FAULT_LEVELS[faults], rng, log)
    return rt.run()


def mean_ci(xs):
    n = len(xs)
    m = sum(xs) / n
    if n < 2:
        return m, 0.0
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    return m, T95.get(n - 1, 1.96) * sd / math.sqrt(n)


def evaluate(tasks, policy, monitoring, recovery, faults, seeds, noise_scale=1.0):
    """Per-seed means over tasks, then mean +- t95 CI over seeds."""
    per_seed, labels, causes = [], Counter(), Counter()
    for s in seeds:
        rs = [run_episode(t, policy, monitoring, recovery, faults, s, noise_scale=noise_scale) for t in tasks]
        err = [r for r in rs if r["had_error"]]
        per_seed.append(dict(
            success=sum(r["success"] for r in rs) / len(rs),
            steps=sum(r["model_calls"] for r in rs) / len(rs),
            tool_calls=sum(r["tool_calls"] for r in rs) / len(rs),
            messages=sum(r["messages"] for r in rs) / len(rs),
            recovery_rate=(sum(r["success"] for r in err) / len(err)) if err else float("nan"),
            error_rate=len(err) / len(rs)))
        for r in rs:
            labels[r["label"].split(":")[0] + (":" + r["label"].split(":")[1] if r["label"].startswith("wrong") else "")] += 1
            if not r["success"]:
                causes[r["cause"] or "unknown"] += 1
    out = {}
    for k in per_seed[0]:
        vals = [p[k] for p in per_seed if not math.isnan(p[k])]
        m, c = mean_ci(vals) if vals else (float("nan"), 0.0)
        out[k] = {"mean": round(m, 4), "ci95": round(c, 4)}
    out["per_seed_success"] = [round(p["success"], 4) for p in per_seed]
    out["taxonomy"] = dict(labels)
    out["failure_cause"] = dict(causes)
    return out
