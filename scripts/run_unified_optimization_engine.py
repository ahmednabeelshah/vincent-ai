#!/usr/bin/env python3
"""CLI entry point for the Vincent AI Unified Optimization & Intelligence Engine."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from vincent.optimization_engine import (
    EngineConfig,
    UnifiedOptimizationEngine,
    build_compatibility_matrix,
    build_master_registry,
    build_source_coverage_audit,
    render_markdown_report,
    validate_registry,
)
from vincent.optimization_engine.cache import atomic_write_json


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Vincent AI unified optimization benchmark engine (Stages A-G).")
    parser.add_argument("--cache-dir", default=str(REPO_ROOT / ".vincent_opt_cache"), help="Persistent resumable cache directory.")
    parser.add_argument("--output-dir", default=str(REPO_ROOT / "docs" / "research" / "optimization_engine"), help="Output directory for artifacts.")
    parser.add_argument("--stages", default="A,B,C,D,E,F,G", help="Comma-separated stages to execute.")
    parser.add_argument("--seed", type=int, default=0, help="Deterministic screening seed.")
    parser.add_argument("--source-digest", default="main", help="Git SHA or source digest tag.")
    parser.add_argument("--native-checkpoint-dir", default=None, help="Optional read-only V9B checkpoint directory.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore prior stage checkpoints.")
    parser.add_argument("--export-artifacts", action="store_true", help="Write registry, audit, compatibility matrix, and REPORT.md.")
    args = parser.parse_args()

    registry = build_master_registry()
    errors = validate_registry(registry)
    if errors:
        print("REGISTRY VALIDATION FAILED:", errors, file=sys.stderr)
        return 1

    audit = build_source_coverage_audit()
    compat = build_compatibility_matrix(registry)

    cfg = EngineConfig(
        cache_dir=args.cache_dir,
        source_digest=args.source_digest,
        seed=args.seed,
        stages=[s.strip().upper() for s in args.stages.split(",") if s.strip()],
        native_checkpoint_dir=args.native_checkpoint_dir,
        resume=not args.no_resume,
    )
    engine = UnifiedOptimizationEngine(cfg)
    run_result = engine.run()

    if args.export_artifacts:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(out_dir / "master_registry.json", registry)
        atomic_write_json(out_dir / "source_coverage_audit.json", audit)
        atomic_write_json(out_dir / "compatibility_matrix.json", compat)
        atomic_write_json(out_dir / "run_result.json", run_result)
        report_md = render_markdown_report(registry, audit, compat, run_result)
        (out_dir / "REPORT.md").write_text(report_md, encoding="utf-8")

    b_counts = run_result.get("stage_results", {}).get("B", {}).get("summary_counts", {})
    e_promoted = [s["stack_id"] for s in run_result.get("stage_results", {}).get("E", {}).get("promoted_to_stage_f", [])]
    print(json.dumps({
        "status": "OK",
        "deduplicated_method_count": registry["deduplicated_method_count"],
        "mandatory_checklist_covered": f"{registry['mandatory_checklist_covered']}/{registry['mandatory_checklist_count']}",
        "completed_stages": run_result["completed_stages"],
        "stage_b_summary": b_counts,
        "stage_e_promoted": e_promoted,
        "cache_entries": run_result["cache_entries"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
