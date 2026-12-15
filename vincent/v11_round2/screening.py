"""Synthetic engineering study using the actual Vincent neural architecture."""

from dataclasses import asdict
from pathlib import Path
from statistics import mean
import time

import torch

from vincent.neural_fusion.v10_resume import Budget
from vincent.neural_fusion.v11_distillation import (
    SparseStepDistribution, TeacherArtifact, TeacherSample, TeacherSpec,
    compute_artifact_sha256, student_byte_spans,
)
from vincent.neural_fusion.v11_execution import RunJournal
from vincent.neural_fusion.vincent_native.architecture import CHECKPOINT_SCHEMA, VincentNativeLM
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from .benchmark import audit_splits, baseline_predictions, build_panel, digest
from .learning import retention_gate, rng_for, select_arms, task_metrics
from .neural import NativePolicy, Settings, WorkMeter
from .study import Stage, evaluate_slice, fuse_training_cache, stage_identity, train_slice

DEFAULT_ARMS = {
    "sft": [Stage("sft")],
    "distill": [Stage("distill")],
    "rlvr": [Stage("rlvr")],
    "self_train": [Stage("self_train")],
    "curriculum": [Stage("sft", curriculum=True)],
    "replay": [Stage("sft", replay=True)],
    "combined": [Stage("sft", 2, True, True), Stage("distill", 2, True, True),
                 Stage("rlvr", 4, True, True), Stage("self_train", 2, True, True)],
}
BOUNDS = {"max_bytes": 128 * 1024**2, "max_attempts": 4096}


def tiny_native(tokenizer, seed):
    # A true native attention/router/peer graph with synthetic fixture weights.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        peers = [{"repo": f"fixture-{i}", "revision": "a" * 40, "kind": "matrix_proj",
                  "in_dim": 8, "out_dim": 8} for i in range(2)]
        model = VincentNativeLM({
            "schema": CHECKPOINT_SCHEMA, "source_backbone": None, "vocab_size": tokenizer.vocab_size,
            "d_model": 16, "num_heads": 2, "kv_latent_dim": 8, "max_seq_len": 256,
            "use_int8_peer_weights": False, "layer_peer_specs": [peers],
        })
        for _, peer in model.iter_peers():
            peer.weight.copy_(torch.eye(8) * .1)
    return model


def _warm(model, tokenizer, settings, rows, steps, seed, budget):
    policy = NativePolicy(model, tokenizer, settings, "cpu", 1)
    meter = WorkMeter(100_000_000, budget)
    for step in range(steps):
        # Cycle domains with a fixed randomized row draw within each domain.
        domain = rows[step % 4 * (len(rows)//4)].domain
        eligible = [row for row in rows if row.domain == domain]
        row = eligible[int(digest([seed, step])[:12], 16) % len(eligible)]
        policy.update("sft", row, meter, rng_for(policy.device, seed, step))
    return policy, meter.counters()


@torch.no_grad()
def _synthetic_teacher(policy, train, identity, meter):
    # These are real forward distributions from two small synthetic teacher
    # models on teacher-forced TRAIN responses. No provider or external data.
    tok = policy.tokenizer
    spec = TeacherSpec(
        f"fixture-{identity}", f"fixture/teacher-{identity}", digest(identity)[:40], True, tok.vocab_size,
        tok.sha256(), {}, id_to_bytes=tok.id_to_bytes, whitespace_style="raw",
    )
    samples = []
    for task in train:
        prefix = policy.prefix(task.prompt)
        ids, spans = student_byte_spans(tok, task.gold)
        meter.charge(len(prefix) + len(ids) - 1)
        out = policy.student(policy._ids(prefix + ids[:-1]))["logits"][0, len(prefix) - 1:]
        probs = out.float().softmax(-1)
        values, indices = probs.topk(32, dim=-1)
        steps = tuple(SparseStepDistribution(tuple(i.tolist()), tuple(v.tolist())) for v, i in zip(values, indices))
        samples.append(TeacherSample(task.task_id, task.prompt, task.gold, "train", tuple(spans), steps))
    return TeacherArtifact(spec, tuple(samples), compute_artifact_sha256(spec, samples))


def _adaptive_metrics(rows, name):
    measurements = [r[name] if name != "greedy" else r["greedy_cost"] for r in rows]
    success = [r["passed"] if name == "greedy" else r[name]["passed"] for r in rows]
    coverage = len(rows) if name == "greedy" else sum(not r[name]["abstained"] for r in rows)
    return {"correct": sum(success), "n": len(rows), "coverage_count": coverage,
            "accuracy": mean(success), "mean_tokens": mean(r["generated_tokens"] for r in measurements),
            "mean_work": mean(r["used"] for r in measurements),
            "mean_latency_seconds": mean(r["seconds"] for r in measurements),
            "mean_verifications": mean(r["verifications"] for r in measurements)}


def run_screening(seeds, root, *, work_cap=3_000_000, per_domain=32, max_new_tokens=12,
                  seconds_per_seed=420, arms=None):
    if (not 2 <= len(seeds) <= 10 or len(set(seeds)) != len(seeds) or not 20 <= seconds_per_seed <= 850
            or not 5000 <= work_cap <= 100_000_000):
        raise ValueError("invalid synthetic study bounds")
    arms = DEFAULT_ARMS if arms is None else arms
    panels = {seed: build_panel(seed, per_domain=per_domain) for seed in seeds}
    heldout = [row.task_id for panel in panels.values() for split in ("test_a", "test_b") for row in panel[split]]
    if len(set(heldout)) != len(heldout):
        raise ValueError("evaluation panels repeat across experiment seeds")
    settings = Settings(max_new_tokens=max_new_tokens, train_head=True, learning_rate=.005)
    results = []
    root = Path(root)
    for seed, panel in panels.items():
        budget = Budget(seconds_per_seed)
        started = time.monotonic()
        train, replay = panel["train"], panel["replay"]
        tok = VincentNeutralTokenizer.train(
            [text for task in train + replay for text in (task.prompt, task.gold)], num_merges=160
        )
        parent, warm_work = _warm(tiny_native(tok, seed), tok, settings, replay, 32, seed, budget)
        teacher_artifacts, teacher_work = [], []
        if any(stage.method == "distill" for recipe in arms.values() for stage in recipe):
            for i in range(2):
                teacher_seed = seed + 100 + i
                teacher, cost = _warm(tiny_native(tok, teacher_seed), tok, settings, train, 24, teacher_seed, budget)
                extraction = WorkMeter(100_000_000, budget)
                teacher_artifacts.append(_synthetic_teacher(teacher, train, teacher_seed, extraction))
                teacher_work.append({"warmup": cost, "cache": extraction.counters()})
                del teacher
            fused, fusion = fuse_training_cache(teacher_artifacts, train, tok, settings.max_context)
        else:
            fused, fusion = None, None

        result = {"seed": seed, "audit": audit_splits(panel), "parent_warmup_work": warm_work,
                  "teacher_offline_work": teacher_work, "teacher_sha256": [a.artifact_sha256 for a in teacher_artifacts],
                  "fusion": fusion, "tokenizer_sha256": tok.sha256(), "arms": {}}
        parent_identity = ["synthetic-native-parent-v1", seed, tok.sha256(), warm_work]
        scope = root / f"seed-{seed}"
        eval_identity = stage_identity(parent_identity, seed, settings, (), panel, [], "cpu", {
            "evaluation": "greedy", "scope": "synthetic",
        })
        parent_score, parent_rows = evaluate_slice(parent, panel, seed=seed, identity=eval_identity,
                                                  root=scope / "parent", bounds=BOUNDS, budget=budget)
        if parent_score["status"] != "EVALUATION_COMPLETE":
            raise RuntimeError("synthetic parent evaluation exceeded budget")
        result["arms"]["parent"] = parent_score
        tests = panel["test_a"] + panel["test_b"]
        for name, bits in baseline_predictions(train, tests, seed).items():
            result["arms"][name] = {"test": task_metrics(
                [{"domain": task.domain, "passed": bit} for task, bit in zip(tests, bits)]
            )}
        for name, stages in arms.items():
            began = time.monotonic()
            identity = stage_identity(parent_identity, seed, settings, stages, panel, teacher_artifacts, "cpu", {
                "arm": name, "work_cap": work_cap, "max_attempts": 512,
            })
            policy = NativePolicy(parent.student, tok, settings, "cpu", 1)
            journal = RunJournal(scope / name / "train", identity, **BOUNDS)
            trained = train_slice(policy, panel, stages, seed=seed, work_cap=work_cap,
                                  max_attempts_per_stage=512, journal=journal, checkpoint_bytes=512 * 1024,
                                  checkpoint_every=32, budget=budget, distilled=fused)
            if trained["status"] != "TRAINING_COMPLETE":
                raise RuntimeError(f"synthetic training exceeded budget in {name}")
            adaptive = name == "combined"
            evaluation, rows = evaluate_slice(
                policy, panel, seed=seed, identity={**identity, "checkpoint": trained["checkpoint_sha256"],
                                                     "adaptive": adaptive},
                root=scope / name / "evaluate", bounds=BOUNDS, budget=budget, adaptive=adaptive,
            )
            if evaluation["status"] != "EVALUATION_COMPLETE":
                raise RuntimeError(f"synthetic evaluation exceeded budget in {name}")
            result["arms"][name] = {**evaluation, **trained, "status": "COMPLETE",
                                    "retention_gate": retention_gate(parent_rows["retention"], rows["retention"]),
                                    "wall_seconds": time.monotonic() - began}
            if adaptive:
                result["adaptive_verifier_assisted"] = {
                    mode: _adaptive_metrics(rows["test_a"] + rows["test_b"], mode)
                    for mode in ("greedy", "adaptive", "fixed")
                }
        result["seconds"] = time.monotonic() - started
        results.append(result)

    return {
        "schema": "vincent-round2-synthetic-study-v1",
        "evidence": "SYNTHETIC_ENGINEERING_VALIDATION_ONLY",
        "promotion_allowed": False,
        "settings": asdict(settings), "seeds": list(seeds), "work_cap_per_arm": work_cap,
        "work_measure": "128*n+n^2 per forward, 3x for gradient sequence; offline teacher cost itemized",
        "checkpoint_schema": "vincent-round2-delta-v1",
        "hypothesis": "Native RLVR, verification and curriculum improve independently held-out exact accuracy within matched work and retention budgets",
        "minimum_gain": .02, "journal_scope": "synthetic CPU study",
        "training_recipes": {name: [asdict(s) for s in recipe] for name, recipe in arms.items()},
        "results": results, "paired_vs_sft": select_arms(results),
    }
