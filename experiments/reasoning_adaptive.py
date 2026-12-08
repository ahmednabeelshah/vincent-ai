"""Run the intelligence-per-token comparison and write docs/results/reasoning_adaptive.json.

SIMULATED solvers only (no language model, no API, no GPU, no downloads). See
vincent/benchmarks/reasoning_adaptive.py for the noise model and docs/research/reasoning_adaptive.md.

    OMP_NUM_THREADS=1 nice -n 10 /opt/vvenv/bin/python experiments/reasoning_adaptive.py
"""
from __future__ import annotations

import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.benchmarks.reasoning_adaptive import POLICIES, SELECT_POLICIES, evaluate  # noqa: E402
from vincent.benchmarks.reasoning_bench import load_suite, validate_suite  # noqa: E402

LABEL = ("SIMULATED solvers with stated, uncalibrated noise parameters - not a language model. Numbers measure "
         "the inference policies under that noise model on a 32-task operator-authored suite; they are not model "
         "capability results.")


def main() -> int:
    started = time.time()
    suite = load_suite()
    validation = validate_suite(suite)
    report = evaluate(suite, seeds=(0, 1, 2, 3, 4), policies=POLICIES + SELECT_POLICIES)
    out = {"label": LABEL, "suite": suite.name, "suite_version": suite.version, "suite_sha256": suite.digest,
           "suite_validation": {"discriminates": validation["discriminates"], "skipped": validation["skipped"],
                                "must_pass": sum(len(t["must_pass"]) for t in validation["tasks"]),
                                "must_fail": sum(len(t["must_fail"]) for t in validation["tasks"])},
           "python": platform.python_version(), "wall_seconds": None, **report}
    out["wall_seconds"] = round(time.time() - started, 1)
    path = ROOT / "docs" / "results" / "reasoning_adaptive.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({p: {n: (s["accuracy"], s["tokens_per_task"], s["acc_per_1k_tokens"])
                          for n, s in v["policies"].items()} for p, v in out["profiles"].items()}, indent=1))
    return 0 if validation["discriminates"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
