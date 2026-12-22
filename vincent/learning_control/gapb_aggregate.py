"""Pre-registered analysis of gap study round B (docs/research_intelligence/LEARNING_CONTROL_GAPB_PREREG_20261222.md). Fixed before any result seed ran.

All comparisons are paired by seed (same initial weights, data order, steps). A weighting or rehearsal arm A with matched null N against the control:
  SUPPORTED iff mean(gain) >= 0.03, gain > 0 on at least 4 of 5 seeds (2 of 3 at long horizon: all 3), mean(margin over N) >= 0.015, margin > 0 on at least
  4 of 5 seeds (2 of 3), and every guard holds. Gain targets: W5 content_acc, C copy_number_acc (whole numbers), D derived_number_acc (whole numbers),
  A letter_acc_given_gold, K letter_acc_given_gold, R1 and R4 A_content_acc after the second phase (continual retention).
  Guards (format must not buy reasoning, nor the reverse): template accuracy not more than 0.03 below control (0.01 at long horizon),
  content_exact not more than 0.01 below control, retention_ce not more than 0.10 above control (native160 only), B_content_acc not more than 0.03
  below control (continual only).
Bank contribution (stand-in): the banks are useful computation iff the control beats BOTH nobank and bankperm on content_acc by at least 0.03 on average and on at
  least 4 of 5 seeds (all 3 at long horizon). bankre (other random banks) and the post hoc ablation of the trained control are descriptive.
Everything else is descriptive. The stand-in banks are frozen random int8 weights: a verdict here says nothing about the real foreign weights of the 617M model."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .gapb import NULL_OF

GAIN, MARGIN = 0.03, 0.015


def get(rec: Dict[str, Any], name: str) -> float:
    f = rec["final"]
    if "A" in f and isinstance(f["A"], dict):          # continual record
        if name == "A_content_acc":
            return f["A"]["content_acc"]
        if name == "B_content_acc":
            return f["B"]["content_acc"]
        if name == "A_forgetting":
            return rec["phase1"]["A"]["content_acc"] - f["A"]["content_acc"]
        raise KeyError(name)
    if name == "retention_ce":
        return f["retention"]["response_ce"]
    if name == "template_acc":
        return f["tf"]["acc_by_class"]["template"]
    if name in ("copy_number_acc", "derived_number_acc", "content_exact", "format_exact", "full_exact"):
        return f["reasoning"][name]          # gapA records have no reasoning block: use only records produced by the round B code
    return f["tf"][name]


def by_arm(records: List[Dict[str, Any]], protocol: str) -> Dict[str, Dict[int, Dict[str, Any]]]:
    out: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for r in records:
        if r["protocol"] == protocol:
            if r["seed"] in out.setdefault(r["arm"], {}):
                raise ValueError(f"duplicate record {r['protocol']} {r['arm']} seed {r['seed']}")
            out[r["arm"]][r["seed"]] = r
    return out


def _mean(xs):
    return round(statistics.mean(xs), 4)


def verdict(arms, arm: str, n: int) -> Dict[str, Any]:
    null, target = NULL_OF[arm], None
    from .gapb import TARGET
    target = TARGET[arm]
    seeds = sorted(set(arms.get("control", {})) & set(arms.get(arm, {})) & set(arms.get(null, {})))
    if len(seeds) < n:
        return {"arm": arm, "null": null, "target": target, "status": "INCOMPLETE", "seeds": seeds}
    cont = "A_content_acc" in (target,)
    gain = [get(arms[arm][s], target) - get(arms["control"][s], target) for s in seeds]
    margin = [get(arms[arm][s], target) - get(arms[null][s], target) for s in seeds]
    need = n - 1 if n == 5 else n            # 4 of 5, 3 of 3
    need_m = 4 if n == 5 else 2
    guards: Dict[str, bool] = {}
    extra: Dict[str, float] = {}
    if cont:
        d_b = [get(arms[arm][s], "B_content_acc") - get(arms["control"][s], "B_content_acc") for s in seeds]
        guards["B_content_not_worse"] = statistics.mean(d_b) >= -0.03
        extra["mean_B_content_delta"] = _mean(d_b)
        extra["mean_A_forgetting_arm"] = _mean([get(arms[arm][s], "A_forgetting") for s in seeds])
        extra["mean_A_forgetting_control"] = _mean([get(arms["control"][s], "A_forgetting") for s in seeds])
    else:
        tmpl = [get(arms[arm][s], "template_acc") - get(arms["control"][s], "template_acc") for s in seeds]
        cex = [get(arms[arm][s], "content_exact") - get(arms["control"][s], "content_exact") for s in seeds]
        guards["template_not_worse"] = statistics.mean(tmpl) >= (-0.03 if n == 5 else -0.01)
        guards["content_exact_not_worse"] = statistics.mean(cex) >= -0.01
        extra.update({"mean_template_delta": _mean(tmpl), "mean_content_exact_delta": _mean(cex),
                      "mean_format_exact_delta": _mean([get(arms[arm][s], "format_exact") - get(arms["control"][s], "format_exact") for s in seeds])})
        if n == 5:
            ret = [get(arms[arm][s], "retention_ce") - get(arms["control"][s], "retention_ce") for s in seeds]
            guards["retention_not_worse"] = statistics.mean(ret) <= 0.10
            extra["mean_retention_ce_delta"] = _mean(ret)
    checks = {"mean_gain": statistics.mean(gain) >= GAIN, "gain_seeds": sum(g > 0 for g in gain) >= need,
              "mean_margin": statistics.mean(margin) >= MARGIN, "margin_seeds": sum(g > 0 for g in margin) >= need_m}
    ok = all(checks.values()) and all(guards.values())
    return {"arm": arm, "null": null, "target": target, "status": "SUPPORTED" if ok else "NOT_SUPPORTED", "seeds": seeds,
            "mean_gain": _mean(gain), "gain_per_seed": [round(g, 4) for g in gain], "mean_margin_vs_null": _mean(margin),
            "margin_per_seed": [round(g, 4) for g in margin], "checks": checks, "guards": guards, **extra}


def bank_verdict(arms, n: int) -> Dict[str, Any]:
    seeds = sorted(set(arms.get("control", {})) & set(arms.get("nobank", {})) & set(arms.get("bankperm", {})))
    if len(seeds) < n:
        return {"status": "INCOMPLETE", "seeds": seeds}
    need = 4 if n == 5 else 3
    res: Dict[str, Any] = {"seeds": seeds}
    ok = True
    for a in ("nobank", "bankperm"):
        g = [get(arms["control"][s], "content_acc") - get(arms[a][s], "content_acc") for s in seeds]
        res[a] = {"control_minus_arm_content_acc": _mean(g), "per_seed": [round(x, 4) for x in g],
                  "control_minus_arm_token_acc": _mean([get(arms["control"][s], "token_acc") - get(arms[a][s], "token_acc") for s in seeds]),
                  "control_minus_arm_full_exact": _mean([get(arms["control"][s], "full_exact") - get(arms[a][s], "full_exact") for s in seeds])}
        ok = ok and statistics.mean(g) >= GAIN and sum(x > 0 for x in g) >= need
    if "bankre" in arms and set(seeds) <= set(arms["bankre"]):
        g = [get(arms["control"][s], "content_acc") - get(arms["bankre"][s], "content_acc") for s in seeds]
        res["bankre"] = {"control_minus_arm_content_acc": _mean(g), "per_seed": [round(x, 4) for x in g]}
    ph = [s for s in seeds if "posthoc" in arms["control"][s]["final"]]
    if ph:
        res["posthoc_control_minus_ablated_content_acc"] = {m: _mean([arms["control"][s]["final"]["tf"]["content_acc"] - arms["control"][s]["final"]["posthoc"][m]["content_acc"] for s in ph]) for m in ("none", "perm")}
    res["status"] = "BANKS_USEFUL" if ok else "BANKS_NOT_SHOWN_USEFUL"
    return res


def table(arms, cols) -> str:
    lines = ["| arm | seeds | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
    for a in sorted(arms):
        seeds = sorted(arms[a])
        vals = []
        for c in cols:
            xs = [get(arms[a][s], c) for s in seeds]
            vals.append(f"{statistics.mean(xs):.4f}" + (f" ({statistics.stdev(xs):.4f})" if len(xs) > 1 else ""))
        lines.append(f"| {a} | {len(seeds)} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def emergence(arms, arm: str, key: str = "letter_acc_given_gold", level: float = 0.35) -> Dict[int, Optional[int]]:
    out = {}
    for s, r in sorted(arms.get(arm, {}).items()):
        hit = [h["examples_seen"] for h in r["history"] if h["tf"][key] >= level]
        out[s] = hit[0] if hit else None
    return out


def main(argv=None):
    args = list(argv or sys.argv[1:])
    ref = None
    if "--ref" in args:
        i = args.index("--ref")
        ref = Path(args[i + 1])
        del args[i:i + 2]
    root = Path(args[0])
    recs: List[Dict[str, Any]] = []
    for f in sorted(root.rglob("*.json")):
        d = json.loads(f.read_text())
        recs.extend(d if isinstance(d, list) else [d])
    ref_recs = json.loads(ref.read_text()) if ref else []
    out: Dict[str, Any] = {}
    cols = ("token_acc", "content_acc", "template_acc", "copy_number_acc", "derived_number_acc", "letter_acc_given_gold", "format_exact", "content_exact", "full_exact", "retention_ce")
    n16 = by_arm(recs, "native160")
    if n16:
        out["native160"] = {"table": table(n16, cols), "verdicts": [verdict(n16, a, 5) for a in ("W5", "C", "D", "A") if a in n16], "banks": bank_verdict(n16, 5)}
    lg = by_arm(recs, "long")
    if lg:
        lgc = by_arm([r for r in ref_recs if r["protocol"] == "long" and r["arm"] == "control"], "long")
        lg.setdefault("control", lgc.get("control", {}))
        out["long"] = {"table": table(lg, cols[:-1]), "verdicts": [verdict(lg, a, 3) for a in ("W5", "K") if a in lg], "banks": bank_verdict(lg, 3),
                       "letter_emergence_examples": {a: emergence(lg, a) for a in sorted(lg)}}
    ct = by_arm(recs, "continual160")
    if ct:
        ccols = ("A_content_acc", "B_content_acc", "A_forgetting")
        out["continual160"] = {"table": table(ct, ccols), "verdicts": [verdict(ct, a, 5) for a in ("R1", "R4") if a in ct]}
    ref16 = by_arm([r for r in ref_recs if r["protocol"] == "native160" and r["arm"] == "control"], "native160").get("control", {})
    if ref16 and "control" in n16:
        both = sorted(set(ref16) & set(n16["control"]))
        out["reproducibility_control_vs_gapA"] = {"seeds": both, "max_abs_diff_content_acc": max((abs(get(ref16[s], "content_acc") - get(n16["control"][s], "content_acc")) for s in both), default=None)}
    print(json.dumps(out, indent=1, sort_keys=True))
    for proto, sec in out.items():
        if isinstance(sec, dict) and "table" in sec:
            print(f"\n### {proto}\n\n{sec['table']}\n", file=sys.stderr)
            for v in sec.get("verdicts", []):
                print(json.dumps(v), file=sys.stderr)
            if "banks" in sec:
                print("BANKS " + json.dumps(sec["banks"]), file=sys.stderr)
            if "letter_emergence_examples" in sec:
                print("EMERGENCE " + json.dumps(sec["letter_emergence_examples"]), file=sys.stderr)
    if "reproducibility_control_vs_gapA" in out:
        print("REPRO " + json.dumps(out["reproducibility_control_vs_gapA"]), file=sys.stderr)


if __name__ == "__main__":
    main()
