"""Collapse raw arm result files into one compact, committable table and list missing jobs.

python -m vincent.learning_control.slim RESULTS_DIR OUT.json [--manifest experiments/learning_control/RUN.json]
Keeps everything the independent evaluation needs (per task accuracy, CE, timing, diagnostics summaries) and drops bulky logs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def slim_one(r: Dict) -> Dict:
    f, i = r["final"], r["init"]
    g = f["v2_generation"]
    row = {"arm": r["arm"], "seed": r["seed"], "enc": r["enc"], "resp": r["resp"], "steps": r["steps"], "bs": r["bs"], "lr": r["lr"],
           "seconds": r["seconds"], "mechanisms": r["mechanisms"], "trainable": r["trainable"],
           "final": {"v2_generation": {k: g[k] for k in ("task_accuracy", "per_task", "ci95", "valid_format_rate", "letter_pick_counts", "per_family", "evidence_above_chance")},
                     "dev_task_accuracy": f["dev_generation"]["task_accuracy"],
                     "wide_teacher_forced": f["wide_teacher_forced"], "v2_forced_choice": None if f.get("v2_forced_choice") is None else
                     {k: f["v2_forced_choice"][k] for k in ("forced_choice_mean", "ci95", "letter_pick_counts")}},
           "diagnostics": {"init_grad_norms": i["grad"]["grad_norm_by_group"], "final_grad_norms": f["grad"]["grad_norm_by_group"],
                           "init_family_cos": i["grad"]["mean_family_cosine"], "final_family_cos": f["grad"]["mean_family_cosine"],
                           "final_conflict_frac": f["grad"]["frac_conflicting_pairs"], "init_mean_omit_delta": i["peer_ablation"]["mean_omit_delta"],
                           "final_mean_omit_delta": f["peer_ablation"]["mean_omit_delta"], "final_head": f["head"],
                           "pcgrad_stats": r.get("pcgrad_stats", {})},
           "final_train_loss": r["history"][-1]["train_loss"] if r.get("history") else None}
    return row


def missing(rows: List[Dict], manifest: Dict) -> List[Dict]:
    have = {(r["enc"], r["resp"], r["arm"], r["seed"]) for r in rows}
    out = []
    for cell in manifest["cells"]:
        for arm in cell["arms"]:
            for seed in manifest["seeds"]:
                if (cell["enc"], cell["resp"], arm, seed) not in have:
                    out.append({"enc": cell["enc"], "resp": cell["resp"], "arm": arm, "seed": seed})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("out")
    ap.add_argument("--manifest", default=None)
    a = ap.parse_args(argv)
    rows = [slim_one(json.loads(p.read_text())) for p in sorted(Path(a.dir).rglob("*.json")) if p.name != "summary.json"]
    rows.sort(key=lambda r: (r["enc"], r["resp"], r["arm"], r["seed"]))
    Path(a.out).write_text(json.dumps(rows, sort_keys=True, separators=(",", ":")))
    print(f"{len(rows)} results")
    if a.manifest:
        miss = missing(rows, json.loads(Path(a.manifest).read_text()))
        print("missing:", json.dumps(miss))


if __name__ == "__main__":
    main()
