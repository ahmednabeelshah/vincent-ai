"""Command-Line Interface for Vincent Research Intelligence Phase 3 (Autonomous Scientist).

Usage:
  python -m vincent.scientist.cli inspect
  python -m vincent.scientist.cli programmes
  python -m vincent.scientist.cli benchmark-compute
  python -m vincent.scientist.cli invent-math [--kind activation|gradient|optimizer|memory|routing|stability]
  python -m vincent.scientist.cli validate [--budget configs/phase3_scientist_budget.json] [--out receipt.json] [--no-native]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .algo_engineering import ComputeEngineeringLab
from .contracts import (
    ImmutableAcceptancePolicy,
    Phase3Budget,
    SCIENTIST_SCHEMA_VERSION,
    WORK_INTEGRATION_CONTRACT_VERSION,
    assert_public_cpu_isolation,
)
from .demo import run_phase3_validation_demo
from .math_invention import AdvancedMathInventor
from .programmes import export_programmes_manifest
from .strategy import PHASE3_STRATEGY_ARMS


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vincent-scientist", description="Vincent Autonomous Scientist (Phase 3) CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="Inspect Phase 3 schema, Work contract, immutable policy, and CPU isolation")
    sub.add_parser("programmes", help="Print the four genuine research programmes (A, B, C, D)")
    sub.add_parser("benchmark-compute", help="Synthesize, audit, and benchmark computational engineering algorithms on CPU")

    pm = sub.add_parser("invent-math", help="Synthesize, simplify, and novelty-audit a mathematical mechanism")
    pm.add_argument("--kind", choices=["activation", "gradient", "optimizer", "memory", "routing", "stability"], default="stability")
    pm.add_argument("--seed", type=int, default=261218)

    pv = sub.add_parser("validate", help="Run mandatory Phase 3 public synthetic CPU validation")
    pv.add_argument("--budget", type=Path, default=None)
    pv.add_argument("--out", type=Path, default=None)
    pv.add_argument("--seed", type=int, default=261218)
    pv.add_argument("--steps", type=int, default=24)
    pv.add_argument("--no-native", action="store_true")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        out = {
            "schema": SCIENTIST_SCHEMA_VERSION,
            "work_integration_contract": WORK_INTEGRATION_CONTRACT_VERSION,
            "isolation": assert_public_cpu_isolation(),
            "immutable_acceptance_policy": ImmutableAcceptancePolicy().to_dict(),
            "default_budget": Phase3Budget().to_dict(),
            "strategy_arms": list(PHASE3_STRATEGY_ARMS),
            "operating_modes": ["assisted", "autonomous", "adaptive"],
            "indefinite_scheduling_enabled": False,
            "auto_promoted": False,
            "external_llm_api_used": False,
        }
    elif args.command == "programmes":
        out = export_programmes_manifest()
    elif args.command == "benchmark-compute":
        lab = ComputeEngineeringLab()
        receipts = [lab.benchmark_candidate(ir).to_dict() for ir in lab.synthesize_default_candidates()]
        out = {"schema": SCIENTIST_SCHEMA_VERSION, "benchmarks": receipts}
    elif args.command == "invent-math":
        inv = AdvancedMathInventor(seed=args.seed)
        fn_map = {
            "activation": inv.invent_activation,
            "gradient": inv.invent_gradient_propagation_rule,
            "optimizer": inv.invent_optimizer_equation,
            "memory": inv.invent_memory_update_equation,
            "routing": inv.invent_adaptive_routing_equation,
            "stability": inv.invent_stability_transform,
        }
        out = fn_map[args.kind](seed=args.seed).to_dict()
    elif args.command == "validate":
        budget = Phase3Budget.from_json(args.budget) if args.budget is not None else Phase3Budget()
        out = run_phase3_validation_demo(
            seed=args.seed,
            budget=budget,
            include_native_617m_check=not args.no_native,
            steps_per_arm=args.steps,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    else:
        raise ValueError(f"Unknown command: {args.command}")

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
