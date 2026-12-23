"""Compact text summary of the downloaded benchmark and quality artifacts (standard library only)."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def main(root: str) -> None:
    files = sorted(Path(root).rglob("*.json"))
    rows = []
    for f in files:
        d = json.loads(f.read_text())
        if d.get("protocol") == "bridge-folding-bench-v1":
            print(f"cpu: {d['cpu']['model']} x{d['cpu']['cpus']}")
            for r in d["runs"]:
                if "error" in r:
                    print(r["rows"], r["variant"], "ERROR", r["error"][-200:])
                    continue
                print(f"tokens={r['tokens_per_step']} {r['variant']}: step {r['step_seconds_median']:.3f}s ({r.get('step_speedup_vs_off', 1):.2f}x) "
                      f"fwd768 {r['forward_seconds_768_tokens']:.3f}s ({r.get('forward_speedup_vs_off', 1):.2f}x) rss {r['peak_rss_gib']:.2f}GiB "
                      f"grad_rel_l2 {r.get('grad_rel_l2_vs_off', 0):.2e}" + (f" fold {r['fold_seconds']:.3f}s" if "fold_seconds" in r else ""))
        elif d.get("protocol") == "fold-quality-native160-v1":
            rows += d["rows"]
    if rows:
        by = {(r["arm"], r["seed"]): r for r in rows}
        seeds = sorted({r["seed"] for r in rows})
        for r in sorted(rows, key=lambda r: (r["seed"], r["arm"])):
            print(f"seed {r['seed']} {r['arm']}: content_acc {r['content_acc']:.4f} template_acc {r['template_acc']:.4f} ce {r['ce']:.4f}")
        for arm in ("fold_fp32", "fold_bf16"):
            d = [by[(arm, s)]["content_acc"] - by[("dense_fp32", s)]["content_acc"] for s in seeds
                 if (arm, s) in by and ("dense_fp32", s) in by]
            if d:
                ok = len(d) == 3 and statistics.mean(d) >= -0.01 and min(d) >= -0.02
                print(f"{arm}: mean content_acc delta {statistics.mean(d):+.4f} over {len(d)} seeds, non_inferior {ok}")


if __name__ == "__main__":
    main(sys.argv[1])
