#!/usr/bin/env python3
"""Run the isolated synthetic CPU screening and write an independent receipt."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from vincent.v11_research.experiments import run_compute_matched_cpu_screening


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--state-dir", type=Path)
    args = parser.parse_args()
    config = json.loads((ROOT / "configs/v11_research/v11_cpu_screening_config.json").read_text())
    results = run_compute_matched_cpu_screening(
        seeds=config["seeds"], max_steps=config["max_steps_per_arm"], state_dir=args.state_dir
    )
    args.output.write_text(json.dumps(results, sort_keys=True, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: results[k] for k in (
        "summary_by_arm", "paired_candidate_minus_control_ce", "negative_transfer",
        "retention_transfer", "engineering_verifications",
    )}, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
