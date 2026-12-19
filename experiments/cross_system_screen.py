"""Deterministic public-synthetic screen, Phase 2 hardened.

Corrections over Phase 1:
* No privileged task-domain information at routing time: gate logits come
  from a router learned on the training split only (centroid router over
  the mixed representation).  Domain labels are used to generate data and
  to score, never as an inference input.
* Genuine compute matching: every arm reports deterministic operation
  counts; the framework measures CPU and wall-clock time; compute-matched
  baselines receive the candidate's exact operation budget and must
  consume it (partial/repeated passes), verified by the framework.
* Acceptance requires strict superiority over BOTH the original and the
  compute-matched baseline on every independent seed.
* Independent held-out evaluation (disjoint ids, shifted noise) is
  reported separately and gated.
* Adapter availability for the real Claude/Codex/Gemini modules is
  recorded with provenance; no stand-in is silently substituted.

Synthetic compatibility evidence only.  NOT evidence of actual 617M
intelligence improvement; nothing is promoted from this screen.  No
efficiency claim is made beyond measured cpu/wall seconds and operation
counts in the receipt.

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
from vincent.cross_system.adapters import adapter_status  # noqa: E402
from vincent.cross_system.tensors import Matrix, matmul  # noqa: E402
from vincent.cross_system.validation import EvalOutcome, check_disjoint  # noqa: E402

DIM = 8
DOMAINS = 4
SEEDS = (261219, 31415, 92653)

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

Sample = Tuple[str, int, int, List[float]]  # id, domain, label, row


def make_samples(rng: random.Random, n: int, prefix: str, noise: float = 0.55):
    samples: List[Sample] = []
    for i in range(n):
        domain = rng.randrange(DOMAINS)
        label = 1 if rng.random() < 0.5 else -1
        coeff = label * rng.uniform(0.7, 1.3)
        row = [rng.gauss(0.0, noise) for _ in range(DIM)]
        row[domain] += coeff
        row[domain + DOMAINS] += 0.6 * coeff
        samples.append((f"{prefix}-{i}", domain, label, row))
    return samples


def bank(domain: int):
    def run(hidden: Matrix) -> Matrix:
        return [
            [
                value * (3.0 if c in (domain, domain + DOMAINS) else 0.4)
                for c, value in enumerate(row)
            ]
            for row in hidden
        ]

    return run


BANKS = [bank(d) for d in range(DOMAINS)]


def refine(state: Matrix, anchor: Matrix, step: int) -> Matrix:
    threshold = 0.18 / (step + 1)
    return [
        [
            math.copysign(max(0.0, abs(v) - threshold), v) + 0.05 * anchor[r][c]
            for c, v in enumerate(row)
        ]
        for r, row in enumerate(state)
    ]


def learn_router(train: List[Sample]) -> Matrix:
    """Centroid router learned from training representations only.

    Returns [DOMAINS, DIM] weights; gate logits at inference are
    ``mixed_row @ router.T`` with no domain input."""
    # Second-moment router: domain signal sign carries the label, so the
    # router learns per-domain mean-square energy per coordinate from the
    # training split only.  No domain information is used at inference.
    sums = [[0.0] * DIM for _ in range(DOMAINS)]
    counts = [0] * DOMAINS
    mixed = matmul([row for _, _, _, row in train], MIX)
    for (_, domain, _label, _), mixed_row in zip(train, mixed):
        counts[domain] += 1
        for c in range(DIM):
            sums[domain][c] += mixed_row[c] * mixed_row[c]
    means = [
        [sums[d][c] / max(1, counts[d]) for c in range(DIM)] for d in range(DOMAINS)
    ]
    # Contrast against the cross-domain mean so common energy cancels.
    common = [
        sum(means[d][c] for d in range(DOMAINS)) / DOMAINS for c in range(DIM)
    ]
    return [[means[d][c] - common[c] for c in range(DIM)] for d in range(DOMAINS)]


def build_bridge(train: List[Sample]):
    source = matmul([row for _, _, _, row in train], MIX)
    target = [row for _, _, _, row in train]
    return fit_ridge_alignment(source, target, ridge=0.001), len(train)


def verified_bias(train: List[Sample]) -> float:
    store = ExperienceStore()
    for sid, domain, label, row in train:
        score = math.fsum(row)
        store.record(
            Experience(
                task_id=sid,
                family=f"domain-{domain}",
                level=1,
                prompt="synthetic",
                response=str(label),
                origin="model",
                proposer="model",
                verifier="learning_core.audit",
                verified=(score > 0) == (label > 0),
            )
        )
    examples = curate(store, cap_per_cell=400)
    return 0.02 * (len(examples) / max(1, len(train)))


class Fixture:
    """Per-seed fixture with disjoint train/test/retention/held-out ids."""

    def __init__(self, seed: int):
        self.train = make_samples(random.Random(seed + 1), 320, f"train{seed}")
        self.test = make_samples(random.Random(seed + 3), 400, f"test{seed}")
        self.retention = make_samples(
            random.Random(seed + 4), 200, f"ret{seed}"
        )
        # Independent held-out: different stream, shifted noise level.
        self.heldout = make_samples(
            random.Random(seed + 7919), 400, f"held{seed}", noise=0.75
        )
        train_ids = {s[0] for s in self.train}
        for name, split in (
            ("test", self.test),
            ("retention", self.retention),
            ("heldout", self.heldout),
        ):
            check_disjoint(train_ids, {s[0] for s in split})
        self.router = learn_router(self.train)
        self.bridge, self.n_anchors = build_bridge(self.train)
        # H2: verified-only anchors (independent sign check on train only)
        verified_train = [
            s for s in self.train if (math.fsum(s[3]) > 0) == (s[2] > 0)
        ]
        self.bridge_verified, self.n_verified_anchors = build_bridge(
            verified_train
        )
        self.bias = verified_bias(self.train)

    def gate_logits(self, mixed_row: List[float]) -> List[float]:
        squares = [value * value for value in mixed_row]
        return [
            math.fsum(squares[c] * self.router[d][c] for c in range(DIM))
            for d in range(DOMAINS)
        ]

    def run_once(self, config: IntegrationConfig, samples: List[Sample], bridge=None):
        """One pass; returns (accuracy, operation_counts)."""
        cfg = IntegrationConfig.from_dict(config.to_dict())
        cfg.num_banks = DOMAINS
        cfg.hidden_dim = DIM
        cfg.routing_top_k = 1
        cfg.routing_sparse = True
        cfg.alignment_anchors = self.n_anchors
        integrator = CrossSystemIntegrator(
            cfg, alignment_bridge=bridge or self.bridge, refine_fn=refine
        )
        ops = {
            "mix_ops": 0,
            "router_ops": 0,
            "bank_ops": 0,
            "alignment_ops": 0,
            "refine_ops": 0,
            "correction_ops": 0,
            "score_ops": 0,
        }
        correct = 0
        for _sid, _domain, label, row in samples:
            mixed = matmul([row], MIX)
            ops["mix_ops"] += DIM * DIM
            if cfg.is_enabled(Mechanism.ADAPTIVE_ROUTING):
                logits = [self.gate_logits(mixed[0])]
                ops["router_ops"] += DOMAINS * DIM + DIM
            else:
                logits = [[0.0] * DOMAINS]
            report = integrator.forward(mixed, gate_logits=logits, banks=BANKS)
            if cfg.is_enabled(Mechanism.REPRESENTATION_ALIGNMENT):
                ops["alignment_ops"] += DIM * DIM
            if report.utilization:
                executed = float(report.utilization["executed_bank_rows"])
                ops["bank_ops"] += int(executed) * DIM
            elif cfg.is_enabled(Mechanism.ADAPTIVE_ROUTING):
                ops["bank_ops"] += DOMAINS * DIM
            if report.telemetry is not None:
                ops["refine_ops"] += report.telemetry.steps_executed * DIM
            score = math.fsum(report.output[0])
            ops["score_ops"] += DIM
            if cfg.is_enabled(Mechanism.VERIFIED_LEARNING):
                score -= self.bias
            if cfg.is_enabled(Mechanism.SELF_CORRECTION) and abs(score) < 0.8:
                # Independent second look on low-margin rows only.  Uses the
                # unmixed row as the independent view; counted as compute.
                score = 0.5 * score + 0.5 * math.fsum(row)
                ops["correction_ops"] += DIM
            correct += int((1 if score > 0 else -1) == label)
        return correct / len(samples), ops

    def evaluate(self, config: IntegrationConfig, budget, seed: int, bridge=None) -> EvalOutcome:
        """Framework evaluator.  With an operation budget (compute-matched
        baseline), passes repeat/truncate until the budget is consumed;
        accuracy is measured over the row-passes actually executed."""
        if budget is None:
            accuracy, ops = self.run_once(config, self.test, bridge=bridge)
            retention, retention_ops = self.run_once(config, self.retention, bridge=bridge)
            total = dict(ops)
            for key, value in retention_ops.items():
                total[key] = total.get(key, 0) + value
            return EvalOutcome(
                accuracy=accuracy, retention=retention, operation_counts=total
            )
        # Budgeted execution over test+retention row-passes.
        _, probe_ops = self.run_once(config, self.test[:1])
        per_row = sum(probe_ops.values())
        # Retention is evaluated in the same proportion as the natural arm.
        total_rows = len(self.test) + len(self.retention)
        row_passes = max(1, round(budget / per_row))
        test_passes = max(1, round(row_passes * len(self.test) / total_rows))
        retention_passes = max(1, row_passes - test_passes)

        def budgeted(samples, passes):
            indices = [samples[i % len(samples)] for i in range(passes)]
            return self.run_once(config, indices, bridge=bridge)

        accuracy, ops = budgeted(self.test, test_passes)
        retention, retention_ops = budgeted(self.retention, retention_passes)
        total = dict(ops)
        for key, value in retention_ops.items():
            total[key] = total.get(key, 0) + value
        return EvalOutcome(
            accuracy=accuracy, retention=retention, operation_counts=total
        )


def combined_config() -> IntegrationConfig:
    cfg = IntegrationConfig()
    cfg.enable(*Mechanism)
    cfg.experimental_acknowledged = True
    cfg.num_banks = DOMAINS
    cfg.hidden_dim = DIM
    cfg.routing_top_k = 1
    cfg.routing_sparse = True
    cfg.alignment_anchors = 320
    return cfg


def _routing_cfg(confidence: float) -> IntegrationConfig:
    cfg = IntegrationConfig()
    cfg.enable(Mechanism.ADAPTIVE_ROUTING)
    cfg.num_banks = DOMAINS
    cfg.hidden_dim = DIM
    cfg.routing_top_k = 1
    cfg.routing_sparse = True
    cfg.routing_confidence = confidence
    cfg.alignment_anchors = 320
    return cfg


def _combined_cfg(confidence: float) -> IntegrationConfig:
    cfg = combined_config()
    cfg.routing_confidence = confidence
    return cfg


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

    baseline = IntegrationConfig()
    baseline.num_banks = DOMAINS
    baseline.hidden_dim = DIM
    baseline.routing_top_k = 1
    baseline.routing_sparse = True
    baseline.alignment_anchors = 320

    fixtures = {seed: Fixture(seed) for seed in SEEDS}

    def evaluate(config, budget, seed):
        return fixtures[seed].evaluate(config, budget, seed)

    framework = ValidationFramework(
        baseline, baseline_digest=manifest.digest()
    )
    multi = framework.run_multi_seed(
        evaluate, combined=combined_config(), seeds=SEEDS
    )

    # Independent held-out gate: combined vs baseline vs matched, per seed.
    heldout_rows = []
    for seed in SEEDS:
        fixture = fixtures[seed]
        base_acc, base_ops = fixture.run_once(baseline, fixture.heldout)
        comb_acc, comb_ops = fixture.run_once(
            combined_config(), fixture.heldout
        )
        heldout_rows.append(
            {
                "seed": seed,
                "baseline_accuracy": base_acc,
                "combined_accuracy": comb_acc,
                "baseline_operations": sum(base_ops.values()),
                "combined_operations": sum(comb_ops.values()),
                "combined_beats_baseline": comb_acc > base_acc,
            }
        )

    # Phase 3 bottleneck hypotheses (distinct from rejected Phase 2 arms):
    # H1 router calibration: confidence fallback to dense routing should
    #    protect retention on uncertain rows.
    # H2 verified-only alignment anchors: bridge fitted only on anchors
    #    passing an independent check, training split only.
    # H3 combined + calibration.
    hypotheses = {}
    for name, make_cfg, use_verified_bridge in [
        ("H1_calibrated_routing", lambda: _routing_cfg(0.5), False),
        ("H2_verified_anchor_combined", combined_config, True),
        ("H3_combined_calibrated", lambda: _combined_cfg(0.5), True),
    ]:
        per_seed_rows = []
        for seed in SEEDS:
            fixture = fixtures[seed]
            bridge = fixture.bridge_verified if use_verified_bridge else None
            arm = framework.evaluate_candidate(
                name, make_cfg(),
                lambda c, b, s, fx=fixture, br=bridge: fx.evaluate(c, b, s, bridge=br),
                seed=seed,
            )
            per_seed_rows.append({
                "seed": seed, "accuracy": arm.accuracy,
                "retention": arm.retention, "operations": arm.total_operations,
                "cpu_seconds": arm.cpu_seconds, "wall_seconds": arm.wall_seconds,
                "peak_rss_kb": arm.peak_rss_kb, "verdict": arm.verdict,
                "reasons": arm.reasons, "extra": arm.extra,
            })
        hypotheses[name] = {
            "per_seed": per_seed_rows,
            "accepted_all_seeds": all(
                r["verdict"] == "accepted" for r in per_seed_rows
            ),
        }

    # Gradient interference / retention-acquisition balance sweep.
    from vincent.cross_system import project_retention_gradient
    from vincent.cross_system.tensors import cosine as _cosine
    acquisition = [1.0, -0.5, 0.25, 0.75]
    retention_grad = [-0.8, 0.4, 0.1, -0.6]
    gradient_sweep = {}
    for min_cosine in (-0.5, -0.2, 0.0, 0.2):
        projected = project_retention_gradient(
            acquisition, retention_grad, enabled=True, min_cosine=min_cosine
        )
        gradient_sweep[str(min_cosine)] = {
            "cosine_with_retention": _cosine(projected, retention_grad),
            "cosine_with_acquisition": _cosine(projected, acquisition),
        }

    receipt = {
        "scope": "PUBLIC_SYNTHETIC_ONLY",
        "phase": 3,
        "seeds": list(SEEDS),
        "baseline_digest": manifest.digest(),
        "native_invariants_preserved": {
            "parameters": invariants.parameters,
            "neural_banks": invariants.neural_banks,
            "expansion_blocks": invariants.expansion_blocks,
            "dataset_registrations": invariants.dataset_registrations,
        },
        "routing_input": (
            "learned centroid router over mixed representation, trained on "
            "train split only; no task-domain input at inference"
        ),
        "compute_matching": (
            "operation-count budgets consumed by matched baselines; cpu and "
            "wall seconds measured per arm by the framework"
        ),
        "multi_seed": multi,
        "heldout": {
            "description": "disjoint ids, shifted noise (0.75 vs 0.55)",
            "per_seed": heldout_rows,
            "combined_beats_baseline_all_seeds": all(
                r["combined_beats_baseline"] for r in heldout_rows
            ),
        },
        "adapter_status": adapter_status(),
        "hypotheses": hypotheses,
        "gradient_balance_sweep": gradient_sweep,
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
            "efficiency_claim_basis": (
                "measured cpu/wall seconds and operation counts only"
            ),
        },
    }
    text = json.dumps(receipt, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    summary = multi["summary"]
    for name, row in summary.items():
        print(
            f"{name:36s} acc={row['accuracy_mean']:.4f} "
            f"ops={row['operations_mean']:.0f} "
            f"cpu={row['cpu_seconds_mean']:.3f}s "
            f"verdicts={row['verdicts_per_seed']}"
        )
    print("heldout combined beats baseline all seeds:",
          receipt["heldout"]["combined_beats_baseline_all_seeds"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
