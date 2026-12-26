"""Benchmark C-resident screening kernel throughput (separate from native 617M)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vincent.optimization_engine.c_eval import benchmark_c_resident_throughput


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--num-experiments", type=int, default=4000)
    p.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--chunk-size", type=int, default=250)
    p.add_argument("--dim", type=int, default=32)
    p.add_argument("--steps", type=int, default=16)
    a = p.parse_args()
    receipt = benchmark_c_resident_throughput(
        num_experiments=a.num_experiments,
        workers=a.workers,
        chunk_size=a.chunk_size,
        d=a.dim,
        steps=a.steps,
    )
    print(json.dumps(receipt, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
