"""Compute-efficiency study: difficulty routing vs probe-then-escalate, code-sample selection with
generated inputs, fact-retaining context compression, and latency of the selection/compression paths.

Writes docs/results/efficiency.json. Every section carries a ``kind`` label: ``SIMULATED`` (accuracy of a
simulated solver/reader) or ``REAL`` (real code paths: sandbox runs, compression, timing on this machine).

    OMP_NUM_THREADS=1 nice -n 10 /opt/vvenv/bin/python experiments/efficiency.py
"""
from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vincent.benchmarks import difficulty, fact_retention  # noqa: E402
from vincent.benchmarks.code_selection import Prober  # noqa: E402
from vincent.benchmarks.reasoning_bench import load_suite  # noqa: E402


def code_selection_sandbox(suite) -> dict:
    """REAL: behaviour of the reference and every known wrong program on the generated inputs."""
    prober = Prober()
    rows = []
    for task in suite.tasks:
        if task["domain"] != "code":
            continue
        ref = prober.profile(task["reference"], task)
        cheats = []
        for c in task["cheats"]:
            p = prober.profile(c["code"], task)
            cheats.append({"name": c["name"], "passes_visible": p.visible_ok, "valid": p.valid, "reasons": p.reasons,
                           "same_outputs_as_reference": p.signature == ref.signature})
        rows.append({"task": task["id"], "reference_valid": ref.valid, "cheats": cheats})
    n_cheats = sum(len(r["cheats"]) for r in rows)
    return {"kind": "REAL", "tasks": rows,
            "reference_valid": sum(r["reference_valid"] for r in rows), "n_tasks": len(rows),
            "cheats_passing_visible": sum(c["passes_visible"] for r in rows for c in r["cheats"]),
            "cheats_rejected_by_properties_or_limits": sum(not c["valid"] for r in rows for c in r["cheats"]),
            "cheats_distinguishable_from_reference": sum(not c["same_outputs_as_reference"] for r in rows for c in r["cheats"]),
            "n_cheats": n_cheats, "sandbox_executions": prober.executions,
            "sandbox_seconds_per_program": round(prober.wall / max(1, len(prober.cache)), 3)}


def main() -> int:
    started = time.time()
    suite = load_suite()
    out = {"label": "Mixed: sections marked SIMULATED measure policies under a simulated solver/reader with "
                    "hand-set noise (not a language model); sections marked REAL run the actual code paths "
                    "(sandbox, compression, timing) on this machine.",
           "suite_sha256": suite.digest, "python": platform.python_version(), "cpu_count": os.cpu_count()}
    out["code_selection_sandbox"] = code_selection_sandbox(suite)
    out["routing"] = {"kind": "SIMULATED solver; REAL router/estimator code", **difficulty.evaluate(suite)}
    out["fact_retention"] = {"kind": "REAL compression and retention; SIMULATED reader accuracy",
                             **fact_retention.evaluate()}
    out["latency"] = {"kind": "REAL", **fact_retention.latency()}
    out["wall_seconds"] = round(time.time() - started, 1)
    path = ROOT / "docs" / "results" / "efficiency.json"
    path.write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
    print(json.dumps({"routing": {p: v["policies"] for p, v in out["routing"]["profiles"].items()},
                      "latency": out["latency"]}, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
