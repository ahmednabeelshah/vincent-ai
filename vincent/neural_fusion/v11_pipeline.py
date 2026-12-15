"""Vincent AI V11 — Unified End-to-End Orchestration Pipeline.

Connects all 7 V11 modules into one coherent standalone workflow over a single
``VincentNativeLM`` + ``VincentNeutralTokenizer`` without any external LLM APIs:
1. Multi-teacher knowledge distillation & leakage check (``v11_distillation``)
2. CPU-first / optional-GPU unified training with atomic resume (``v11_trainer``)
3. Extended YaRN RoPE context & tamper-evident semantic memory (``v11_context_memory``)
4. Compressed Latent KV-cache & trunk INT8 quantized inference (``v11_inference``)
5. Independent verified reasoning & monotone self-correction (``v11_reasoning``)
6. Autonomous coding & secure sandboxed verification (``v11_coding_agent``)
7. Reproducible baseline-vs-V11 comparative benchmarks (``v11_benchmarks``)
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import torch

from .v11_benchmarks import build_v11_benchmark_suite, compare_v11_models, run_v11_benchmark
from .v11_coding_agent import AutonomousCodingAgent, SecurePythonSandbox
from .v11_context_memory import PersistentSemanticMemory, apply_v11_yarn_rope
from .v11_distillation import (
    TeacherArtifact,
    V11DistillationConfig,
    fuse_multi_teacher_targets,
)
from .v11_inference import V11InferenceConfig, V11InferenceEngine, quantize_model_trunk_int8
from .v11_reasoning import ReasoningConfig, V11ReasoningEngine
from .v11_trainer import V11TrainerConfig, V11UnifiedTrainer
from .vincent_native.architecture import VincentNativeLM
from .vincent_native.tokenizer import VincentNeutralTokenizer

__all__ = ["run_v11_end_to_end"]


def run_v11_end_to_end(
    parent_model: VincentNativeLM,
    tokenizer: VincentNeutralTokenizer,
    teacher_artifacts: Sequence[TeacherArtifact],
    work_dir: Path,
    *,
    trainer_config: Optional[V11TrainerConfig] = None,
    target_context_len: int = 256,
    benchmark_seed: int = 20261215,
) -> Dict[str, Any]:
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    t_cfg = trainer_config or V11TrainerConfig(
        distillation=V11DistillationConfig(steps=6, batch_size=2, max_seq_len=128, ngram_leak_n=5),
        device_policy="cpu",
    )

    examples, fusion_audit = fuse_multi_teacher_targets(tokenizer, teacher_artifacts, config=t_cfg.distillation)
    train_ex = [e for e in examples if e.split == "train"]
    replay_ex = [e for e in examples if e.split == "replay"]
    heldout_ex = [e for e in examples if e.split == "heldout"]
    teacher_dims = {a.spec.teacher_id: a.spec.hidden_dim for a in teacher_artifacts if a.spec.hidden_dim}

    trainer = V11UnifiedTrainer(parent_model, tokenizer, t_cfg, teacher_dims=teacher_dims)
    resume_file = work_dir / "v11_trainer_resume.pt"
    v11_model, train_receipt = trainer.fit(
        train_ex,
        replay_examples=replay_ex,
        heldout_examples=heldout_ex,
        resume_path=resume_file,
    )

    yarn_report = apply_v11_yarn_rope(v11_model, target_max_seq_len=max(target_context_len, v11_model.max_seq_len))
    mem_db = work_dir / "v11_semantic_memory.sqlite"
    with PersistentSemanticMemory(mem_db, embed_dim=64) as memory:
        memory.add("Standard perpetual taker fee is 0.1% per side.", entity="fees", fact_key="taker", split_tag="general")
        memory.add("Maximum single-trade risk budget is 2% of equity.", entity="risk", fact_key="max_risk", split_tag="general")
        mem_integrity = memory.verify_integrity()

        q_model, quant_report = quantize_model_trunk_int8(v11_model, quantize_lm_head=False, min_elements=32)
        base_engine = V11InferenceEngine(parent_model, tokenizer, config=V11InferenceConfig(quantize_kv_int8=False))
        v11_engine = V11InferenceEngine(
            q_model,
            tokenizer,
            config=V11InferenceConfig(quantize_kv_int8=True, repetition_penalty=1.05),
            memory=memory,
        )

        reasoning_eng = V11ReasoningEngine(
            lambda p, temp, s: v11_engine.generate(p, max_new_tokens=16, temperature=temp, use_memory=True)["generated_text"],
            config=ReasoningConfig(effort="low"),
        )
        reasoning_sample = reasoning_eng.solve(
            "Solve 2x + 4 = 10 for x. End with 'ANSWER: <integer>'.",
            verification_spec={"verifier": "exact_math", "linear_equation": {"a": 2, "b": 4, "c": 10}},
        )

        coding_agent = AutonomousCodingAgent(
            lambda p, r: v11_engine.generate(p, max_new_tokens=20, temperature=0.0)["generated_text"],
            sandbox=SecurePythonSandbox(timeout_s=2.0),
            max_rounds=1,
            run_mutation_audit=False,
        )
        coding_sample = coding_agent.solve("Write add(a, b).", "assert add(1, 2) == 3")

        tasks, suite_meta = build_v11_benchmark_suite(seed=benchmark_seed)
        train_prompts = [e.prompt for e in train_ex] + [e.prompt for e in replay_ex]
        probe_x = torch.tensor([train_ex[0].input_ids[: min(16, len(train_ex[0].input_ids))]], dtype=torch.long)
        probe_y = torch.tensor([train_ex[0].labels[: probe_x.shape[1]]], dtype=torch.long)
        if not bool((probe_y[:, 1:] != -100).any()):
            probe_y = probe_x.clone()
            probe_y[:, :2] = -100

        base_bench = run_v11_benchmark(
            "vincent_parent_baseline",
            lambda p: base_engine.generate(p, max_new_tokens=12, temperature=0.0)["generated_text"],
            tasks=tasks,
            training_texts=train_prompts,
            model=parent_model,
            probe_ids=probe_x,
            probe_labels=probe_y,
        )
        v11_bench = run_v11_benchmark(
            "vincent_v11_candidate",
            lambda p: v11_engine.generate(p, max_new_tokens=12, temperature=0.0, use_memory=True)["generated_text"],
            tasks=tasks,
            training_texts=train_prompts,
            model=v11_model,
            probe_ids=probe_x,
            probe_labels=probe_y,
        )
        comparison = compare_v11_models(base_bench, v11_bench)

    receipt = {
        "schema": "vincent-v11-end-to-end-receipt-v1",
        "source_backbone": None,
        "external_api_calls": 0,
        "fusion_audit": fusion_audit,
        "training": train_receipt,
        "context_extension": yarn_report,
        "memory_integrity": mem_integrity,
        "trunk_quantization": quant_report,
        "reasoning_probe": {
            "verified": reasoning_sample.final_verification.verified,
            "abstained": reasoning_sample.abstained,
            "samples_used": reasoning_sample.samples_used,
            "correction_rounds_used": reasoning_sample.correction_rounds_used,
        },
        "coding_probe": {
            "verified": coding_sample.verified,
            "security_safe": coding_sample.final_sandbox.security_scan.safe,
        },
        "benchmark_suite": suite_meta,
        "benchmark_comparison": comparison,
    }
    (work_dir / "v11_pipeline_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    return receipt
