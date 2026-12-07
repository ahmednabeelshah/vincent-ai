#!/usr/bin/env python3
"""CLI: python scripts/train.py {sft|dpo|grpo|merge} --config configs/sft_qwen3_32b_qlora.yaml [--run]   (default: dry run)"""
import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vincent.training import jobs  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("job", choices=["sft", "dpo", "grpo", "merge"])
p.add_argument("--config", required=True)
p.add_argument("--run", action="store_true", help="actually train (downloads weights, uses the GPU). Default is a dry run.")
a = p.parse_args()
cfg = yaml.safe_load(Path(a.config).read_text())
print(json.dumps(getattr(jobs, f"run_{a.job}")(cfg, dry_run=not a.run), indent=1, default=str))
