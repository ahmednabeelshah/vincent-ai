"""Merges batch_curve outputs (one JSON per seed) and prints the pre-registered verdicts. Usage: python -m experiments.cpu_folding_batch.batch_summary DIR"""
import json
import sys
from pathlib import Path

from experiments.cpu_folding_batch.batch_curve import decide


def main(root: str) -> None:
    rows = []
    for p in sorted(Path(root).rglob("batch_*.json")):
        rows += json.loads(p.read_text())["rows"]
    for r in sorted(rows, key=lambda r: (r["seed"], r["arm"])):
        pts = " ".join(f"{p['examples']}:{p['content_acc']:.4f}/{p['retention_acc']:.4f}" for p in r["points"])
        print(f"seed {r['seed']} {r['arm']:8s} content/retention {pts} train_s {r['points'][-1]['train_s']}")
    for arm, v in decide(rows).items():
        print(arm, json.dumps(v, sort_keys=True))


if __name__ == "__main__":
    main(sys.argv[1])
