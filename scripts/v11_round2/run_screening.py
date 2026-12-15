"""Run a bounded native CPU screen using generated engineering fixtures."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vincent.v11_round2.screening import run_screening


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v11_round2/screening.json")
    parser.add_argument("--journal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = json.loads(args.config.read_bytes())
    result = run_screening(root=args.journal, **config)
    result["source_commit"] = os.environ.get("GITHUB_SHA")
    result["ci_run_id"] = os.environ.get("GITHUB_RUN_ID")
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "seeds": result["seeds"], "paired_vs_sft": result["paired_vs_sft"],
        "scores": {str(s["seed"]): {arm: value["test"]["correct"] for arm, value in s["arms"].items()}
                   for s in result["results"]},
    }, sort_keys=True))


if __name__ == "__main__":
    main()
