"""Stdlib aggregation of stage-2 results with the paired-seed rule used by the promotion gate.

Reads arm_<arm>_s<seed>.json, mined_s<seed>.json and backtrack_s<seed>.json from a directory and prints one JSON
document. Rule: an arm is retained only if its gain over the compute-matched control is positive on EVERY seed and
the mean gain is at least MIN_GAIN. The standard error of one seed is about 2 points (n=600), so a single-seed
difference below that is noise.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

MIN_GAIN = 0.02
METRICS = {"process_em": lambda r: r["greedy_process_em"], "final_only_em": lambda r: r["greedy_final_only_em"],
           "verified_pass_at_4": lambda r: r["verified_pass_at_4"]}


def load(d: Path, pattern: str):
    return {int(p.stem.split("_s")[-1]): json.loads(p.read_text()) for p in sorted(d.glob(pattern))}


def aggregate(d: Path) -> dict:
    arms = {}
    for name in ("control", "fail_cell_fresh", "frontier"):
        arms[name] = load(d, f"arm_{name}_s*.json")
    seeds = sorted(arms["control"])
    out = {"seeds": seeds, "min_gain": MIN_GAIN, "arms": {}, "base": {}, "backtrack": {}}
    mined = load(d, "mined_s*.json")
    for s in seeds:
        if s in mined:
            out["base"][s] = mined[s]["base_eval"]
    for name, runs in arms.items():
        if name == "control" or not runs:
            continue
        ss = [s for s in seeds if s in runs]      # an arm is judged on the seeds it was actually run on
        res = {}
        for m, f in METRICS.items():
            deltas = [f(runs[s]) - f(arms["control"][s]) for s in ss]
            res[m] = {"deltas": [round(x, 4) for x in deltas], "mean": round(st.mean(deltas), 4),
                      "retained": bool(deltas) and all(x > 0 for x in deltas) and st.mean(deltas) >= MIN_GAIN}
        res["seeds"] = ss
        res["max_cell_repeat"] = [round(runs[s]["max_cell_repeat"], 2) for s in ss]
        out["arms"][name] = res
    out["control_over_base_process_em"] = {s: round(arms["control"][s]["greedy_process_em"] - mined[s]["base_eval"]["greedy_process_em"], 4)
                                          for s in seeds if s in mined}
    bt = load(d, "backtrack_s*.json")
    for s, r in bt.items():
        out["backtrack"][s] = {k: r[k] for k in ("greedy_failures", "restart_recovered", "backtrack_recovered", "restart_pass", "backtrack_pass")}
    if bt:
        diffs = [r["backtrack_recovered"] - r["restart_recovered"] for r in bt.values()]
        out["backtrack_minus_restart_recovered"] = {"per_seed": diffs, "mean": round(st.mean(diffs), 2), "all_positive": all(x > 0 for x in diffs)}
    return out


if __name__ == "__main__":
    print(json.dumps(aggregate(Path(sys.argv[1])), indent=1, sort_keys=True))
