"""Unified Command-Line Interface for Vincent Intelligence Factory.

Usage:
  python -m vincent.factory.cli inspect-registry
  python -m vincent.factory.cli list-modules
  python -m vincent.factory.cli generate-tasks --domain trading --count 5 --complexity 2
  python -m vincent.factory.cli audit-datasets
  python -m vincent.factory.cli estimate-arch --template vincent-native-expanded-1p2b
  python -m vincent.factory.cli demo [--out receipt.json] [--no-native]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .cognitive import DETERMINISTIC_UTILITY_REGISTRY, list_cognitive_modules
from .compiler import ArchitectureCompiler
from .contracts import ResourceBudget
from .curriculum import CurriculumEngine, DOMAINS
from .demo import run_end_to_end_demo
from .knowledge import KnowledgeAcquisitionEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vincent-factory", description="Vincent Intelligence Factory CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect-registry", help="List registered architecture templates and components")
    sub.add_parser("list-modules", help="List all 16 trainable cognitive modules and deterministic utilities")
    sub.add_parser("audit-datasets", help="Audit Vincent's 29 registered datasets under fail-closed policy")

    p_est = sub.add_parser("estimate-arch", help="Estimate parameter count & memory for an architecture template")
    p_est.add_argument("--template", default="vincent-native-617m-canonical")

    p_gen = sub.add_parser("generate-tasks", help="Stream procedural verifiable tasks from the curriculum engine")
    p_gen.add_argument("--domain", choices=list(DOMAINS), default="trading")
    p_gen.add_argument("--split", choices=["train", "calibration", "heldout", "retention"], default="train")
    p_gen.add_argument("--count", type=int, default=5)
    p_gen.add_argument("--complexity", type=int, default=1)
    p_gen.add_argument("--ood", action="store_true")

    p_demo = sub.add_parser("demo", help="Run the full 12-step synthetic Intelligence Factory demonstration")
    p_demo.add_argument("--out", type=Path, default=None)
    p_demo.add_argument("--budget", type=Path, default=None)
    p_demo.add_argument("--seed", type=int, default=261218)
    p_demo.add_argument("--no-native", action="store_true", help="Skip 27-bank/56-block VincentNativeLM bridge check")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inspect-registry":
        comp = ArchitectureCompiler()
        out = {
            "templates": comp.registry.list_templates(),
            "components": comp.registry.list_components(),
        }
    elif args.command == "list-modules":
        out = {
            "trainable_cognitive_modules": list_cognitive_modules(),
            "deterministic_utilities": DETERMINISTIC_UTILITY_REGISTRY,
        }
    elif args.command == "audit-datasets":
        kae = KnowledgeAcquisitionEngine()
        ds = kae.list_datasets()
        out = {
            "total_datasets": len(ds),
            "approved_for_training": sum(1 for d in ds if d.training_approved),
            "datasets": [d.to_dict() for d in ds],
        }
    elif args.command == "estimate-arch":
        comp = ArchitectureCompiler()
        spec = comp.registry.get_template(args.template)
        out = comp.estimate_spec_parameters(spec)
    elif args.command == "generate-tasks":
        eng = CurriculumEngine()
        tasks = list(
            eng.iter_tasks(
                [args.domain],
                split=args.split,
                count=args.count,
                complexity=args.complexity,
                ood_structure=args.ood,
            )
        )
        out = {"domain": args.domain, "split": args.split, "tasks": [t.to_dict() for t in tasks]}
    elif args.command == "demo":
        budget = ResourceBudget.from_json(str(args.budget)) if args.budget else ResourceBudget()
        out = run_end_to_end_demo(
            seed=args.seed,
            budget=budget,
            include_native_bridge_check=not args.no_native,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    else:
        raise ValueError(f"Unknown command: {args.command}")

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
