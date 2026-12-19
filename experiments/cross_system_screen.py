"""Deterministic public-synthetic screen for cross-system integration.

Exercises baseline, each mechanism alone, the combined configuration and a
compute-matched baseline through ``ValidationFramework``.  This is a
compatibility and accounting screen on synthetic data.  It is NOT evidence
of actual 617M intelligence improvement, and no arm is promoted from it.

Run:  python3 experiments/cross_system_screen.py [--out receipt.json]
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vincent.cross_system import (  # noqa: E402
    CheckpointManifest,
    CrossSystemIntegrator,
    Experience,
    ExperienceStore,
    IntegrationConfig,
    Mechanism,
    NativeInvariants,
    ValidationFramework,
    curate,
    fit_ridge_alignment,
    gradient_diagnostics,
    load_shared_baseline,
    parameter_utilization,
)
from vincent.cross_system.tensors import Matrix, matmul  # noqa: E402

DIM = 8
DOMAINS = 4
SEEDS = (261219, 31415, 92653)

# Fixed mixing matrix: the "other system's" representation basis.  The
# alignment bridge must learn its inverse from anchor pairs.
MIX: Matrix = [
    [1.0, 0.6, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0],
    [0.6, 1.0, 0.5, 0.0, 0.0, 0.2, 0.0, 0.0],
    [0.0, 0.5, 1.0, 0.6, 0.0, 0.0, 0.3, 0.0],
    [0.0, 0.0, 0.6, 1.0, 0.5, 0.0, 0.0, 0.2],
    [0.3, 0.0, 0.0, 0.5, 1.0, 0.6, 0.0, 0.0],
    [0.0, 0.2, 0.0, 0.0, 0.6, 1.0, 0.5, 0.0],
    [0.0, 0.0, 0.3, 0.0, 0.0, 0.5, 1.0, 0.6],
    [0.0, 0.0, 0.0, 0.2, 0.0, 0.0, 0.6, 1.0],
]


def make_samples(rng: random.Random, n: int):
    samples = []
    for _ in range(n):
        domain = rng.randrange(DOMAINS)
        label = 1 if rng.random() < 0.5 else -1
        coeff = label * rng.uniform(0.7, 1.3)
        row = [rng.gauss(0.0, 0.55) for _ in range(DIM)]
        row[domain] += coeff
        row[domain + DOMAINS] += 0.6 * coeff
        samples.append((domain, label, row))
    return samples


def bank(domain: int):
    def run(hidden: Matrix) -> Matrix:
        out = []
        for row in hidden:
            out.append(
                [
                    value * (3.0 if c in (domain, domain + DOMAINS) else 0.4)
                    for c, value in enumerate(row)
                ]
            )
        return out

    return run


BANKS = [bank(d) for d in range(DOMAINS)]


def refine(state: Matrix, anchor: Matrix, step: int) -> Matrix:
    """Soft-threshold denoising refinement (shared-weight stand-in)."""
    threshold = 0.18 / (step + 1)
    return [
        [
            math.copysign(max(0.0, abs(v) - threshold), v) + 0.05 * anchor[r][c]
            for c, v in enumerate(row)
        ]
        for r, row in enumerate(state)
    ]


def build_bridge(rng: random.Random):
    anchors = make_samples(rng, 240)
    source = matmul([row for _, _, row in anchors], MIX)
    target = [row for _, _, row in anchors]
    return fit_ridge_alignment(source, target, ridge=0.001), len(anchors)


def verified_bias(rng: random.Random) -> float:
    """Verified-learning arm: curate verified examples, estimate score bias."""
    store = ExperienceStore()
    for i, (domain, label, row) in enumerate(make_samples(rng, 160)):
        score = math.fsum(row)
        store.record(
            Experience(
                task_id=f"train-{i}",
                family=f"domain-{domain}",
                level=1,
                prompt=f"domain {domain}",
                response=str(label),
                origin="model",
                proposer="model",
                verifier="learning_core.audit",
                verified=(score > 0) == (label > 0),
            )
        )
    examples = curate(store, cap_per_cell=400)
    # Bias estimated only from curated (verified, deduped) examples.
    return 0.02 * (len(examples) / 160.0)


def evaluate_factory(seed: int):
    rng = random.Random(seed)
    bridge, n_anchors = build_bridge(random.Random(seed + 1))
    bias = verified_bias(random.Random(seed + 2))
    test = make_samples(random.Random(seed + 3), 400)
    retention = make_samples(random.Random(seed + 4), 200)

    def run(config: IntegrationConfig, samples, repeats: int):
        cfg = IntegrationConfig.from_dict(config.to_dict())
        cfg.num_banks = DOMAINS
        cfg.routing_top_k = 1
        cfg.routing_sparse = True
        cfg.alignment_anchors = n_anchors
        integrator = CrossSystemIntegrator(
            cfg, alignment_bridge=bridge, refine_fn=refine
        )
        correct = 0
        compute = 0.0
        for domain, label, row in samples:
            mixed = matmul([row], MIX)
            logits = [[0.0] * DOMAINS]
            logits[0][domain] = 4.0  # task context, as in the Codex screen
            total_score = 0.0
            for _ in range(repeats):
                report = integrator.forward(
                    mixed, gate_logits=logits, banks=BANKS
                )
                score = math.fsum(report.output[0])
                if cfg.is_enabled(Mechanism.VERIFIED_LEARNING):
                    score -= bias
                if cfg.is_enabled(Mechanism.SELF_CORRECTION) and abs(score) < 0.8:
                    # Independent second look on low-margin rows only.
                    score = 0.5 * score + 0.5 * math.fsum(row)
                    compute += 0.25
                total_score += score
                if report.utilization:
                    compute += float(report.utilization["executed_fraction"])
                else:
                    compute += 1.0
                if report.telemetry is not None:
                    compute += 0.25 * report.telemetry.steps_executed
            predicted = 1 if total_score > 0 else -1
            correct += int(predicted == label)
        accuracy = correct / len(samples)
        return accuracy, compute / len(samples)

    def evaluate(config: IntegrationConfig, compute_budget: float):
        # A larger budget buys the baseline repeated evaluation (ensembling);
        # mechanism arms spend their budget inside the pipeline instead.
        repeats = max(1, round(compute_budget)) if not config.any_enabled() else 1
        accuracy, compute = run(config, test, repeats)
        retention_accuracy, _ = run(config, retention, repeats)
        return accuracy, retention_accuracy, compute

    return evaluate


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    invariants = NativeInvariants()
    manifest = load_shared_baseline(
        CheckpointManifest(
            baseline_id="vincent-native-parent-fixture",
            native={
                "parameters": invariants.parameters,
                "neural_banks": invariants.neural_banks,
                "expansion_blocks": invariants.expansion_blocks,
                "dataset_registrations": invariants.dataset_registrations,
            },
            optimizer={"step": 0, "state_digest": "fixture", "groups": ["all"]},
        ).to_dict()
    )

    per_seed = []
    for seed in SEEDS:
        framework = ValidationFramework(baseline_digest=manifest.digest())
        receipt = framework.run_ablation(evaluate_factory(seed))
        per_seed.append(receipt.to_dict())

    # Aggregate accuracy/retention across seeds; keep every arm visible.
    arm_names = [arm["name"] for arm in per_seed[0]["arms"]]
    aggregated = []
    for name in arm_names:
        rows = [
            arm for receipt in per_seed for arm in receipt["arms"] if arm["name"] == name
        ]
        aggregated.append(
            {
                "name": name,
                "mechanisms": rows[0]["mechanisms"],
                "accuracy_mean": math.fsum(r["accuracy"] for r in rows) / len(rows),
                "retention_mean": math.fsum(r["retention"] for r in rows) / len(rows),
                "compute_units_mean": math.fsum(r["compute_units"] for r in rows)
                / len(rows),
                "cpu_seconds_total": math.fsum(r["cpu_seconds"] for r in rows),
                "verdicts": [r["verdict"] for r in rows],
                "rejection_reasons": [
                    reason for r in rows for reason in r["rejection_reasons"]
                ],
            }
        )

    receipt = {
        "scope": "PUBLIC_SYNTHETIC_ONLY",
        "seeds": list(SEEDS),
        "baseline_digest": manifest.digest(),
        "native_invariants_preserved": {
            "parameters": invariants.parameters,
            "neural_banks": invariants.neural_banks,
            "expansion_blocks": invariants.expansion_blocks,
            "dataset_registrations": invariants.dataset_registrations,
        },
        "arms_aggregated": aggregated,
        "per_seed": per_seed,
        "diagnostics": {
            "gradient_interference": gradient_diagnostics(
                {
                    "acquisition": [1.0, -0.5, 0.25],
                    "retention": [-0.8, 0.4, 0.1],
                    "routing": [0.3, 0.3, -0.2],
                }
            ),
            "parameter_utilization": parameter_utilization(
                {"banks": [1.0, 0.0, 2.0, 0.0], "router": [0.1, 0.2]},
                {"banks": [0.5, 0.0, -0.25, 0.0], "router": [0.05, -0.05]},
            ),
        },
        "claims": {
            "actual_617m_intelligence_improvement": False,
            "synthetic_or_public_fixture_only": True,
            "automatic_promotion": False,
            "databricks_submitted": False,
            "gpu_or_paid_compute": False,
        },
    }
    text = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
