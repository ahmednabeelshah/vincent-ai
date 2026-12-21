"""Independent re-evaluation of arm results. python -m vincent.learning_control.independent_eval DIR_OR_SLIM_JSON [--out FILE]

Deliberately shares no code with aggregate.py: a different test (paired sign-flip permutation over tasks, Holm corrected across arms),
plus stability and CPU cost screens. An arm is SELECTED only if every screen passes:
  gain      mean paired v2 accuracy gain >= MIN_GAIN
  sign      gain > 0 for every seed
  test      Holm adjusted permutation p < ALPHA
  quality   held-out response CE not worse than control by more than CE_TOLERANCE
  stability across seed std of arm accuracy <= max(STD_FLOOR, 2 x control std) and no seed below its paired control by more than DROP
  cpu       mean training seconds not above control by more than CPU_OVERHEAD (relative)
Intelligence and output quality come first: a screen failing on gain, sign, test, quality or stability rejects the arm outright; the CPU
screen only flags an arm (it never lets a worse arm win and never rejects a clearly better one: it is reported as a cost, not a veto)."""
from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path

MIN_GAIN = 0.03
ALPHA = 0.05
CE_TOLERANCE = 0.02
STD_FLOOR = 0.03
DROP = 0.03
CPU_OVERHEAD = 0.15
PERMS = 20000


def load(d):
    if Path(d).is_file():
        return json.loads(Path(d).read_text())
    return [json.loads(p.read_text()) for p in sorted(Path(d).rglob("*.json")) if p.name != "summary.json" and "arm" in p.read_text()[:200]]


def perm_p(task_deltas, seed=5):
    """Two-sided paired sign-flip permutation test. task_deltas[t] = gain on task t averaged over seeds."""
    rng = random.Random(seed)
    n = len(task_deltas)
    obs = abs(sum(task_deltas) / n)
    hits = 0
    for _ in range(PERMS):
        s = sum(d if rng.random() < 0.5 else -d for d in task_deltas) / n
        if abs(s) >= obs - 1e-12:
            hits += 1
    return (hits + 1) / (PERMS + 1)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, running = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        adj[i] = running
    return adj


def evaluate(results):
    cells = defaultdict(lambda: defaultdict(dict))
    for r in results:
        cells[(r["enc"], r["resp"])][r["arm"]][r["seed"]] = r
    report = []
    for (enc, resp), arms in sorted(cells.items()):
        ctrl = arms.get("control")
        if not ctrl:
            continue
        rows = {}
        names = [a for a in sorted(arms) if a != "control"]
        for a in names:
            seeds = sorted(set(arms[a]) & set(ctrl))
            if not seeds:
                continue
            acc = lambda r: r["final"]["v2_generation"]["per_task"]
            n_tasks = len(acc(ctrl[seeds[0]]))
            per_seed_gain = [sum(x - y for x, y in zip(acc(arms[a][s]), acc(ctrl[s]))) / n_tasks for s in seeds]
            task_delta = [sum(acc(arms[a][s])[t] - acc(ctrl[s])[t] for s in seeds) / len(seeds) for t in range(n_tasks)]
            ce_delta = statistics.mean(arms[a][s]["final"]["wide_teacher_forced"]["response_ce"] - ctrl[s]["final"]["wide_teacher_forced"]["response_ce"] for s in seeds)
            arm_acc = [arms[a][s]["final"]["v2_generation"]["task_accuracy"] for s in seeds]
            ctl_acc = [ctrl[s]["final"]["v2_generation"]["task_accuracy"] for s in seeds]
            sd = lambda v: statistics.pstdev(v) if len(v) > 1 else 0.0
            secs = statistics.mean(arms[a][s]["seconds"] for s in seeds) / statistics.mean(ctrl[s]["seconds"] for s in seeds) - 1.0
            rows[a] = {"seeds": seeds, "gain": statistics.mean(per_seed_gain), "per_seed_gain": per_seed_gain, "p": perm_p(task_delta),
                       "ce_delta": ce_delta, "arm_std": sd(arm_acc), "ctrl_std": sd(ctl_acc), "cpu_overhead": secs,
                       "trainable": arms[a][seeds[0]]["trainable"]["trainable_fp32"]}
        adj = holm([rows[a]["p"] for a in rows])
        for a, q in zip(rows, adj):
            r = rows[a]
            r["p_holm"] = q
            r["screens"] = {"gain": r["gain"] >= MIN_GAIN, "sign": min(r["per_seed_gain"]) > 0, "test": q < ALPHA,
                            "quality": r["ce_delta"] <= CE_TOLERANCE,
                            "stability": r["arm_std"] <= max(STD_FLOOR, 2 * r["ctrl_std"]) and min(r["per_seed_gain"]) > -DROP,
                            "cpu": r["cpu_overhead"] <= CPU_OVERHEAD}
            core = all(r["screens"][k] for k in ("gain", "sign", "test", "quality", "stability"))
            r["verdict"] = "SELECTED" if core else "REJECTED"
            r["cpu_flag"] = bool(core and not r["screens"]["cpu"])
        report.append({"enc": enc, "resp": resp, "control_mean": statistics.mean(r["final"]["v2_generation"]["task_accuracy"] for r in ctrl.values()), "arms": rows})
    return report


def render(report):
    out = []
    for c in report:
        out.append(f"### independent: enc={c['enc']} resp={c['resp']} control mean={c['control_mean']:.4f}")
        out.append("| arm | gain | per seed | p (Holm) | CE delta | std arm/ctrl | cpu overhead | verdict |")
        out.append("|---|---|---|---|---|---|---|---|")
        for a, r in c["arms"].items():
            out.append("| {} | {:+.4f} | {} | {:.4f} | {:+.4f} | {:.3f}/{:.3f} | {:+.1%} | {}{} |".format(
                a, r["gain"], [round(g, 3) for g in r["per_seed_gain"]], r["p_holm"], r["ce_delta"], r["arm_std"], r["ctrl_std"],
                r["cpu_overhead"], r["verdict"], " (cpu flag)" if r["cpu_flag"] else ""))
        out.append("")
    return chr(10).join(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rep = evaluate(load(a.dir))
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1, sort_keys=True))
    print(render(rep))


if __name__ == "__main__":
    main()
