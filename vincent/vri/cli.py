"""Command-Line Interface for Vincent Research Intelligence (VRI).

Usage:
  python -m vincent.vri.cli inspect
  python -m vincent.vri.cli discover-math [--role activation|optimizer|memory|propagation] [--differentiable]
  python -m vincent.vri.cli invent-arch [--d-model 48] [--generations 3]
  python -m vincent.vri.cli demo [--budget configs/vri_budget.json] [--out receipt.json] [--no-native]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional

from .arch_invention import ArchitectureInventionEngine
from .contracts import VIF_BRIDGE_CONTRACT_VERSION, VRI_SCHEMA_VERSION, VRIBudget, assert_public_cpu_isolation
from .demo import run_vri_end_to_end_demo
from .math_discovery import MathDiscoveryEngine
from .meta_research import STRATEGY_ARMS
from .synthesis import AlgorithmSynthesisEngine


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="vincent-vri", description="Vincent Research Intelligence (VRI) CLI")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("inspect", help="Inspect VRI schema, contracts, strategy arms, and CPU isolation")

    p_math = sub.add_parser("discover-math", help="Synthesize a validated mathematical mechanism")
    p_math.add_argument("--role", choices=["activation", "optimizer", "memory", "propagation"], default="activation")
    p_math.add_argument("--differentiable", action="store_true")
    p_math.add_argument("--seed", type=int, default=261218)

    p_arch = sub.add_parser("invent-arch", help="Evolve and sandbox-validate a novel neural architecture DAG")
    p_arch.add_argument("--d-model", type=int, default=48)
    p_arch.add_argument("--generations", type=int, default=3)
    p_arch.add_argument("--seed", type=int, default=261218)

    p_demo = sub.add_parser("demo", help="Run the full public synthetic VRI <-> VIF end-to-end demonstration")
    p_demo.add_argument("--budget", type=Path, default=None)
    p_demo.add_argument("--out", type=Path, default=None)
    p_demo.add_argument("--seed", type=int, default=261218)
    p_demo.add_argument("--steps", type=int, default=36)
    p_demo.add_argument("--no-native", action="store_true")

    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "inspect":
        out = {
            "schema": VRI_SCHEMA_VERSION,
            "vif_bridge_contract": VIF_BRIDGE_CONTRACT_VERSION,
            "isolation": assert_public_cpu_isolation(),
            "default_budget": VRIBudget().to_dict(),
            "meta_strategy_arms": list(STRATEGY_ARMS),
            "operating_modes": ["assisted", "autonomous", "adaptive"],
            "indefinite_scheduling_enabled": False,
            "auto_promoted": False,
            "external_llm_api_used": False,
        }
    elif args.command == "discover-math":
        eng = MathDiscoveryEngine(seed=args.seed)
        if args.role == "activation":
            prog = eng.synthesize_activation(seed=args.seed, use_differentiable=args.differentiable)
        elif args.role == "optimizer":
            prog = eng.synthesize_optimizer_rule(seed=args.seed)
        elif args.role == "memory":
            prog = eng.synthesize_memory_rule(seed=args.seed)
        else:
            prog = eng.synthesize_propagation_rule(seed=args.seed)
        out = prog.to_dict()
    elif args.command == "invent-arch":
        math_eng = MathDiscoveryEngine(seed=args.seed)
        arch_eng = ArchitectureInventionEngine(seed=args.seed)
        synth = AlgorithmSynthesisEngine(arch_eng)
        act = math_eng.synthesize_activation(seed=args.seed, use_differentiable=True)
        evolved = arch_eng.evolve_architectures(
            d_model=args.d_model,
            preferred_ops=("gated_recurrence", "discovered_activation", "causal_salience_attn"),
            math_activation=act,
            generations=args.generations,
            population_size=6,
            seed=args.seed,
        )
        bundle = synth.synthesize_and_validate(evolved[0])
        out = {
            "graph": evolved[0].to_dict(),
            "resources": arch_eng.estimate_graph_resources(evolved[0]),
            "ir": bundle.ir.to_dict(),
            "validation": bundle.validation.to_dict(),
        }
    elif args.command == "demo":
        budget = VRIBudget.from_json(args.budget) if args.budget is not None else VRIBudget()
        out = run_vri_end_to_end_demo(
            seed=args.seed,
            budget=budget,
            include_native_bridge_check=not args.no_native,
            steps_per_arm=args.steps,
        )
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=2, sort_keys=True), encoding="utf-8")
    else:
        raise ValueError(f"Unknown VRI command: {args.command}")

    print(json.dumps(out, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
