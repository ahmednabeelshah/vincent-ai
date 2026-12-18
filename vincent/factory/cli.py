"""Unified Command-Line Interface for Vincent Intelligence Factory.

Usage:
  python -m vincent.factory.cli inspect
  python -m vincent.factory.cli modules
  python -m vincent.factory.cli curriculum --domain trading --count 5 --complexity 2
  python -m vincent.factory.cli audit-datasets
  python -m vincent.factory.cli compile --template vincent-native-expanded-1p2b
  python -m vincent.factory.cli demo [--out DIR] [--steps 120]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence

from .cognitive import DETERMINISTIC_UTILITY_REGISTRY, list_cognitive_modules
from .compiler import ArchitectureCompiler
from .contracts import FACTORY_SCHEMA_VERSION, ResourceBudget, assert_public_cpu_isolation
from .curriculum import DOMAINS, CurriculumEngine
from .demo import run_factory_demonstration
from .knowledge import KnowledgeAcquisitionEngine


def _print_json(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="vincent-factory", description="Vincent Intelligence Factory CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="Inspect platform capabilities, templates, and isolation status")
    sub.add_parser("modules", help="List all trainable cognitive modules vs deterministic utilities")
    sub.add_parser("audit-datasets", help="Audit Vincent's 29-dataset registry (fail-closed)")

    p_cur = sub.add_parser("curriculum", help="Generate verifiable procedural tasks")
    p_cur.add_argument("--domain", choices=DOMAINS, default="trading")
    p_cur.add_argument("--split", choices=("train", "calibration", "heldout", "retention"), default="train")
    p_cur.add_argument("--count", type=int, default=3)
    p_cur.add_argument("--complexity", type=int, default=1)
    p_cur.add_argument("--ood", action="store_true")
    p_cur.add_argument("--seed", type=int, default=261218)

    p_comp = sub.add_parser("compile", help="Inspect/estimate an architecture template")
    p_comp.add_argument("--template", default="vincent-native-617m-canonical")

    p_demo = sub.add_parser("demo", help="Run the full end-to-end public synthetic Factory demonstration")
    p_demo.add_argument("--out", type=Path, default=None)
    p_demo.add_argument("--steps", type=int, default=120)
    p_demo.add_argument("--baseline-steps", type=int, default=110)
    p_demo.add_argument("--seed", type=int, default=261218)
    p_demo.add_argument("--skip-native-bridge", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "inspect":
        compiler = ArchitectureCompiler()
        _print_json(
            {
                "schema": FACTORY_SCHEMA_VERSION,
                "isolation": assert_public_cpu_isolation(),
                "default_budget": ResourceBudget().to_dict(),
                "architecture_templates": compiler.registry.list_templates(),
                "cognitive_modules_count": len(list_cognitive_modules()),
                "curriculum_domains": list(DOMAINS),
            }
        )
        return 0

    if args.command == "modules":
        _print_json(
            {
                "trainable_cognitive_modules": list_cognitive_modules(),
                "deterministic_utilities": DETERMINISTIC_UTILITY_REGISTRY,
            }
        )
        return 0

    if args.command == "audit-datasets":
        engine = KnowledgeAcquisitionEngine()
        _print_json(engine.audit_registry())
        return 0

    if args.command == "curriculum":
        eng = CurriculumEngine(master_seed=args.seed)
        tasks = list(
            eng.iter_tasks([args.domain], split=args.split, count=args.count, complexity=args.complexity, ood_structure=args.ood)
        )
        _print_json({"count": len(tasks), "tasks": [t.to_dict() for t in tasks]})
        return 0

    if args.command == "compile":
        compiler = ArchitectureCompiler()
        spec = compiler.registry.get_template(args.template)
        _print_json(
            {
                "spec": spec.to_dict(),
                "spec_digest": spec.digest(),
                "analytical_estimate": compiler.estimate_spec_parameters(spec),
            }
        )
        return 0

    if args.command == "demo":
        receipt = run_factory_demonstration(
            output_dir=args.out,
            seed=args.seed,
            baseline_steps=args.baseline_steps,
            candidate_steps=args.steps,
            verify_native_bridge=not args.skip_native_bridge,
        )
        _print_json(receipt)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
