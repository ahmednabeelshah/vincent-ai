"""Pre-registered analysis of the gap study (docs/research_intelligence/LEARNING_CONTROL_GAP_PREREG_20261222.md). Fixed before any result seed ran.

Decision rule for a corrective arm A with matched null N against the control, over the result seeds (paired by seed, same init, data order, steps):
  target metric m: content_acc (W, S), letter_acc_given_gold (K), retention_ce (R, lower is better).  delta = 0.03 (accuracy) or 0.05 (retention ce).
  gain_s = m(A) - m(control) (sign flipped for retention_ce).  margin_s = m(A) - m(N) (same sign rule).
  SUPPORTED iff mean(gain) >= delta, gain > 0 on at least 4 of 5 seeds, mean(margin) >= delta / 2, margin > 0 on at least 4 of 5 seeds,
  and every guard holds: template accuracy not below control by more than 0.03; retention_ce not above control by more than 0.10 (W, S, K);
  content_acc not below control by more than 0.03 (R).
Nothing else is a decision; every other number is descriptive. One stand-in testbed, so a SUPPORTED arm is only a candidate for a native pilot."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

from .gap import MODES, NULL_OF, TARGET

DELTA = {"content_acc": 0.03, "letter_acc_given_gold": 0.03, "retention_ce": 0.05}
LOWER_BETTER = {"retention_ce"}


def metric(rec: Dict[str, Any], name: str) -> float:
    f = rec["final"]
    if name == "retention_ce":
        return f["retention"]["response_ce"]
    if name == "template_acc":
        return f["tf"]["acc_by_class"]["template"]
    return f["tf"][name]


def by_arm(records: List[Dict[str, Any]], protocol: str) -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for r in records:
        if r["protocol"] == protocol:
            if r["seed"] in out.setdefault(r["arm"], {}):
                raise ValueError(f"duplicate record {r['arm']} seed {r['seed']}")
            out[r["arm"]][r["seed"]] = r
    return out


def verdict(arms: Dict[str, Dict[int, Dict[str, Any]]], arm: str) -> Dict[str, Any]:
    null = NULL_OF[arm]
    m = TARGET[arm]
    sign = -1.0 if m in LOWER_BETTER else 1.0
    seeds = sorted(set(arms.get("control", {})) & set(arms.get(arm, {})) & set(arms.get(null, {})))
    if len(seeds) < 5:
        return {"arm": arm, "null": null, "target": m, "status": "INCOMPLETE", "seeds": seeds}
    gain = [sign * (metric(arms[arm][s], m) - metric(arms["control"][s], m)) for s in seeds]
    margin = [sign * (metric(arms[arm][s], m) - metric(arms[null][s], m)) for s in seeds]
    d = DELTA[m]
    tmpl = [metric(arms[arm][s], "template_acc") - metric(arms["control"][s], "template_acc") for s in seeds]
    ret = [metric(arms[arm][s], "retention_ce") - metric(arms["control"][s], "retention_ce") for s in seeds]
    cont = [metric(arms[arm][s], "content_acc") - metric(arms["control"][s], "content_acc") for s in seeds]
    guards = {"template_not_worse": statistics.mean(tmpl) >= -0.03}
    guards["retention_not_worse"] = (statistics.mean(ret) <= 0.10) if arm[0] != "R" else True
    guards["content_not_worse"] = (statistics.mean(cont) >= -0.03) if arm[0] == "R" else True
    checks = {"mean_gain": statistics.mean(gain) >= d, "gain_seeds": sum(g > 0 for g in gain) >= 4,
              "mean_margin": statistics.mean(margin) >= d / 2, "margin_seeds": sum(g > 0 for g in margin) >= 4}
    ok = all(checks.values()) and all(guards.values())
    return {"arm": arm, "null": null, "target": m, "status": "SUPPORTED" if ok else "NOT_SUPPORTED", "seeds": seeds, "delta": d,
            "mean_gain": round(statistics.mean(gain), 4), "gain_per_seed": [round(g, 4) for g in gain],
            "mean_margin_vs_null": round(statistics.mean(margin), 4), "margin_per_seed": [round(g, 4) for g in margin],
            "checks": checks, "guards": guards, "mean_template_delta": round(statistics.mean(tmpl), 4),
            "mean_retention_ce_delta": round(statistics.mean(ret), 4), "mean_content_delta": round(statistics.mean(cont), 4)}


def table(arms: Dict[str, Dict[int, Dict[str, Any]]]) -> str:
    cols = ("token_acc", "content_acc", "template_acc", "letter_acc_given_gold", "exact_tf", "retention_ce")
    lines = ["| arm | seeds | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for a in MODES:
        if a not in arms:
            continue
        seeds = sorted(arms[a])
        vals = []
        for c in cols:
            xs = [metric(arms[a][s], c) if c != "token_acc" and c != "exact_tf" else arms[a][s]["final"]["tf"][c] for s in seeds]
            vals.append(f"{statistics.mean(xs):.4f}" + (f" ({statistics.stdev(xs):.4f})" if len(xs) > 1 else ""))
        lines.append(f"| {a} | {len(seeds)} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def curve(arms: Dict[str, Dict[int, Dict[str, Any]]], arm: str = "control") -> str:
    recs = [arms[arm][s] for s in sorted(arms.get(arm, {}))]
    if not recs:
        return ""
    steps = [h["step"] for h in recs[0]["history"]]
    lines = ["| examples seen | token_acc | template | number_copy | number_derived | letter | letter given gold | exact_tf | retention ce |", "|---|---|---|---|---|---|---|---|---|"]
    for i, st in enumerate(steps):
        hs = [r["history"][i] for r in recs if i < len(r["history"]) and r["history"][i]["step"] == st]
        if not hs:
            continue
        mean = lambda f: statistics.mean(f(h) for h in hs)
        lines.append(f"| {hs[0]['examples_seen']} | {mean(lambda h: h['tf']['token_acc']):.3f} | " + " | ".join(
            f"{mean(lambda h, c=c: h['tf']['acc_by_class'][c]):.3f}" for c in ("template", "number_copy", "number_derived", "letter")) +
            f" | {mean(lambda h: h['tf']['letter_acc_given_gold']):.3f} | {mean(lambda h: h['tf']['exact_tf']):.4f} | {mean(lambda h: h['retention']['response_ce']):.3f} |")
    return "\n".join(lines)


def main(argv=None):
    root = Path((argv or sys.argv[1:])[0])
    recs = []
    for f in sorted(root.rglob("*.json")):
        d = json.loads(f.read_text())
        recs.extend(d if isinstance(d, list) else [d])
    out: Dict[str, Any] = {"protocols": {}}
    for proto in sorted({r["protocol"] for r in recs}):
        arms = by_arm(recs, proto)
        sec = {"table": table(arms), "arms": sorted(arms)}
        if proto == "native160":
            sec["verdicts"] = [verdict(arms, a) for a in NULL_OF if a in arms]
        if proto == "long":
            sec["control_curve"] = curve(arms)
        out["protocols"][proto] = sec
    print(json.dumps(out, indent=1, sort_keys=True))
    for proto, sec in out["protocols"].items():
        print(f"\n### {proto}\n\n{sec['table']}\n", file=sys.stderr)
        for v in sec.get("verdicts", []):
            print(json.dumps(v), file=sys.stderr)
        if sec.get("control_curve"):
            print("\n" + sec["control_curve"], file=sys.stderr)


if __name__ == "__main__":
    main()
