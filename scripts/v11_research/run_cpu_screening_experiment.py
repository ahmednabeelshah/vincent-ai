#!/usr/bin/env python3
"""Run the Vincent AI V11 governance audit and compute-matched CPU screening experiment.

Writes reproducible outputs under ``docs/v11_research/``:
- ``V11_MODEL_DATASET_AUDIT.md``
- ``v11_cpu_screening_results.json``
- ``V11_TRAINING_AND_EVAL_REPORT.md``
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vincent.v11_research.experiments import (
    render_experiment_report_markdown,
    run_compute_matched_cpu_screening,
)
from vincent.v11_research.ledger_audit import (
    build_complete_governance_ledger,
    render_audit_markdown,
)


def main() -> None:
    docs_dir = ROOT / "docs" / "v11_research"
    docs_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = ROOT / "configs" / "v11_research" / "v11_cpu_screening_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    ledger = build_complete_governance_ledger()
    audit_md = render_audit_markdown(ledger)
    (docs_dir / "V11_MODEL_DATASET_AUDIT.md").write_text(audit_md, encoding="utf-8")

    results = run_compute_matched_cpu_screening(
        seeds=tuple(cfg.get("seeds", [11, 29, 47])),
        max_steps=int(cfg.get("max_steps_per_arm", 24)),
    )
    (docs_dir / "v11_cpu_screening_results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    report_md = render_experiment_report_markdown(results)
    (docs_dir / "V11_TRAINING_AND_EVAL_REPORT.md").write_text(report_md, encoding="utf-8")

    print(
        json.dumps(
            {
                "status": "OK",
                "ledger_sha256": ledger["ledger_sha256"],
                "summary_by_arm": results["summary_by_arm"],
                "engineering_verifications": results["engineering_verifications"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
