"""Aggregate arm results into the pre-registered paired decision. python -m vincent.learning_control.aggregate DIR [--out FILE]

Decision rule (fixed before any run, see docs/research_intelligence/LEARNING_CONTROL_20261221.md):
an arm is ACCEPTED over the matched control only if, over seeds paired with the control (same init, data, batch order, steps),
  (1) the mean paired gain in v2 task accuracy is at least MIN_GAIN,
  (2) the gain is positive for every seed,
  (3) the paired bootstrap 95 percent interval of the gain (resampling tasks, averaged over seeds) excludes zero, and
  (4) held-out response cross entropy is not worse than the control by more than CE_TOLERANCE on average.
Otherwise REJECTED (or INCONCLUSIVE when the control is itself at chance and the arm does not exceed it)."""
from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

MIN_GAIN = 0.03
CE_TOLERANCE = 0.02
CHANCE = 0.25


def _load(d: Path) -> List[Dict]:
    return [json.loads(p.read_text()) for p in sorted(d.rglob("*.json")) if p.name != "summary.json"]


def _boot(deltas: List[List[float]], reps: int = 4000, seed: int = 11):
    """deltas[s][t] = per-task gain for seed s. Resample tasks, average over seeds."""
    n = len(deltas[0])
    rng = random.Random(seed)
    means = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        means.append(sum(sum(d[i] for i in idx) / n for d in deltas) / len(deltas))
    means.sort()
    return means[int(0.025 * reps)], means[int(0.975 * reps) - 1]


def summarize(results: List[Dict]) -> Dict:
    cells: Dict[tuple, Dict[str, Dict[int, Dict]]] = defaultdict(lambda: defaultdict(dict))
    for r in results:
        cells[(r["enc"], r["resp"], r["steps"], r["bs"])][r["arm"]][r["seed"]] = r
    out = {"min_gain": MIN_GAIN, "ce_tolerance": CE_TOLERANCE, "cells": []}
    for key, arms in sorted(cells.items()):
        enc, resp, steps, bs = key
        ctrl = arms.get("control", {})
        cell = {"enc": enc, "resp": resp, "steps": steps, "bs": bs, "arms": {}}
        for arm, by_seed in sorted(arms.items()):
            seeds = sorted(by_seed)
            acc = [by_seed[s]["final"]["v2_generation"]["task_accuracy"] for s in seeds]
            ce = [by_seed[s]["final"]["wide_teacher_forced"]["response_ce"] for s in seeds]
            row = {"seeds": seeds, "v2_accuracy": acc, "v2_mean": round(sum(acc) / len(acc), 4), "response_ce": ce,
                   "ce_mean": round(sum(ce) / len(ce), 4),
                   "valid_format": round(sum(by_seed[s]["final"]["v2_generation"]["valid_format_rate"] for s in seeds) / len(seeds), 4)}
            fc = [by_seed[s]["final"]["v2_forced_choice"] for s in seeds if by_seed[s]["final"].get("v2_forced_choice")]
            if fc:
                row["v2_forced_choice_mean"] = round(sum(x["forced_choice_mean"] for x in fc) / len(fc), 4)
            if arm != "control" and ctrl:
                paired = [s for s in seeds if s in ctrl]
                if paired:
                    d_task = [[a - b for a, b in zip(by_seed[s]["final"]["v2_generation"]["per_task"], ctrl[s]["final"]["v2_generation"]["per_task"])] for s in paired]
                    gains = [sum(d) / len(d) for d in d_task]
                    dce = [by_seed[s]["final"]["wide_teacher_forced"]["response_ce"] - ctrl[s]["final"]["wide_teacher_forced"]["response_ce"] for s in paired]
                    lo, hi = _boot(d_task)
                    mean_gain = sum(gains) / len(gains)
                    ctrl_mean = sum(ctrl[s]["final"]["v2_generation"]["task_accuracy"] for s in paired) / len(paired)
                    ok = mean_gain >= MIN_GAIN and min(gains) > 0 and lo > 0 and sum(dce) / len(dce) <= CE_TOLERANCE
                    row.update({"paired_seeds": paired, "gain_per_seed": [round(g, 4) for g in gains], "gain_mean": round(mean_gain, 4),
                                "gain_ci95": [round(lo, 4), round(hi, 4)], "ce_delta_mean": round(sum(dce) / len(dce), 4),
                                "decision": "ACCEPTED" if ok else ("INCONCLUSIVE" if ctrl_mean <= CHANCE + 0.02 and mean_gain < MIN_GAIN else "REJECTED")})
            cell["arms"][arm] = row
        out["cells"].append(cell)
    return out


def render(summary: Dict) -> str:
    lines = []
    for c in summary["cells"]:
        lines.append(f"### enc={c['enc']} resp={c['resp']} steps={c['steps']} bs={c['bs']}")
        lines.append("| arm | seeds | v2 acc (mean) | per seed | resp CE | gain vs control | gain CI95 | CE delta | decision |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for arm, r in c["arms"].items():
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                arm, len(r["seeds"]), r["v2_mean"], r["v2_accuracy"], r["ce_mean"], r.get("gain_mean", "-"), r.get("gain_ci95", "-"),
                r.get("ce_delta_mean", "-"), r.get("decision", "control")))
        lines.append("")
    return chr(10).join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = _load(Path(a.dir))
    if not res:
        raise SystemExit("no result files found")
    s = summarize(res)
    text = render(s)
    if a.out:
        Path(a.out).write_text(json.dumps(s, indent=1, sort_keys=True))
    print(text)


if __name__ == "__main__":
    main()
