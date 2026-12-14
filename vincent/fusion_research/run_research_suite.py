"""Coordinated runner exercising all 5 Vincent AI parallel engineering workstreams.

Runs offline on free CPU using real repository registries (all 27 peers, all 29
datasets) and deterministic synthetic tensor fixtures so it never duplicates
completed HuggingFace weight downloads (run 49184897485) or paid compute.
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import torch

from ..neural_fusion.vincent_native.architecture import build_vincent_native_model, save_vincent_checkpoint
from ..neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from .compression_dedup import (
    ChunkedTensorDeduplicator,
    ChunkedTensorDeduplicator,
    compress_low_rank_plus_quantized,
    decompress_low_rank_plus_quantized,
    measure_compression_distortion,
)
from .dataset_pipeline import (
    ContaminationGuard,
    PackedMemmapDataset,
    process_and_partition_stream,
    resolve_all_29_datasets,
)
from .eval_suite import build_independent_eval_tasks, compare_eval_reports, evaluate_candidate
from .inference_runtime import run_production_readiness_checks
from .progressive_fusion import (
    align_experts_functionally,
    build_progressive_fusion_plan,
    graft_progressive_wave,
    whitened_svd_bridge,
)
from .quant_adapters import peer_registry_with_profiles
from .unified_training import (
    OnlineDiagonalEWC,
    UnifiedTrainConfig,
    UnifiedVincentTrainer,
    apply_yarn_rope_scaling,
    estimate_databricks_free_memory,
)


def run_all_five_workstreams(out_dir: Path) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    # --- Workstream 1: All-27 progressive fusion, adapters, dedup & LoQ compression ---
    peers_meta = peer_registry_with_profiles()
    fusion_plan = build_progressive_fusion_plan(receipt_store_dir=out_dir / "receipt_store")

    gen = torch.Generator().manual_seed(20261214)
    base_payloads = []
    wave_specs: Dict[str, Any] = {}
    wave_tensors: Dict[Any, Any] = {}
    dedup_store = ChunkedTensorDeduplicator(chunk_bytes=256)

    for idx, p in enumerate(peers_meta):
        repo, rev = p["repo"], p["revision"]
        w_base = torch.randn(12, 16, generator=gen) * 0.2
        dedup_store.register_tensor(f"{repo}:base", w_base, "base_proj")
        base_payloads.append(
            SimpleNamespace(
                repo=repo,
                revision=rev,
                kind="matrix_proj",
                quant_format=p["quant"],
                tensors={"weight": w_base},
                source_hashes={"base": f"{idx:064x}"},
                rights={"resolution_category": "OWNER_RETAINED_RESEARCH_INVENTORY"},
            )
        )
        op = p["operator"]
        bid = f"wave1-{op}"
        if op == "mamba2_ssm_block":
            wave_specs[repo] = [
                dict(repo=repo, revision=rev, kind=op, block_id=bid, in_dim=16, mid_dim=12, out_dim=16, source_hashes={"w": "a" * 64})
            ]
            wave_tensors[(repo, bid)] = {
                "in_proj.weight": torch.randn(24, 16, generator=gen) * 0.2,
                "out_proj.weight": torch.randn(16, 12, generator=gen) * 0.2,
            }
        elif op == "clamped_swiglu_expert":
            wave_specs[repo] = [
                dict(repo=repo, revision=rev, kind=op, block_id=bid, in_dim=16, mid_dim=12, out_dim=16, alpha=1.702, limit=7.0, source_hashes={"w": "b" * 64})
            ]
            wave_tensors[(repo, bid)] = {
                "gate_proj.weight": torch.randn(12, 16, generator=gen) * 0.2,
                "up_proj.weight": torch.randn(12, 16, generator=gen) * 0.2,
                "down_proj.weight": torch.randn(16, 12, generator=gen) * 0.2,
            }
        elif op == "kimi_situ_expert":
            wave_specs[repo] = [
                dict(repo=repo, revision=rev, kind=op, block_id=bid, in_dim=16, mid_dim=12, out_dim=16, activation="situ", beta=4.0, linear_beta=25.0, source_hashes={"w": "c" * 64})
            ]
            wave_tensors[(repo, bid)] = {
                "gate_proj.weight": torch.randn(12, 16, generator=gen) * 0.2,
                "up_proj.weight": torch.randn(12, 16, generator=gen) * 0.2,
                "down_proj.weight": torch.randn(16, 12, generator=gen) * 0.2,
            }
        else:
            wave_specs[repo] = [
                dict(repo=repo, revision=rev, kind="swiglu_expert", block_id=bid, in_dim=16, mid_dim=12, out_dim=16, source_hashes={"w": "d" * 64})
            ]
            wave_tensors[(repo, bid)] = {
                "gate_proj.weight": torch.randn(12, 16, generator=gen) * 0.2,
                "up_proj.weight": torch.randn(12, 16, generator=gen) * 0.2,
                "down_proj.weight": torch.randn(16, 12, generator=gen) * 0.2,
            }

    sample_w = torch.randn(64, 128, generator=gen)
    sample_x_cal = torch.randn(32, 128, generator=gen)
    loq = compress_low_rank_plus_quantized(sample_w, rank=4, quant_mode="nf4", group_size=32)
    loq_dist = measure_compression_distortion(sample_w, decompress_low_rank_plus_quantized(loq), sample_x_cal)
    _, wsvd_stats = whitened_svd_bridge(sample_w, sample_x_cal, target_dim=32)

    # Functional expert alignment verification (permuted identical experts recovered exactly)
    ra = torch.randn(4, 16, generator=gen)
    perm = [2, 0, 3, 1]
    rb = ra[perm]
    acts_a = [torch.randn(16, 8, generator=gen) for _ in range(4)]
    acts_b = [acts_a[i] for i in perm]
    align_report = align_experts_functionally(ra, rb, expert_outputs_a=acts_a, expert_outputs_b=acts_b)

    # --- Workstream 2: All-29 dataset resolution + streaming clean/dedup/decontam/pack ---
    ds29 = resolve_all_29_datasets()
    eval_tasks = build_independent_eval_tasks()
    guard = ContaminationGuard([t["prompt"] for t in eval_tasks], ngram_n=13)

    synth_corpus = [
        {
            "messages": [
                {
                    "role": "user",
                    "content": f"Trading scenario {i}: entry {100 + i} USDT, exit {112 + i} USDT, fee 0.1%. Calculate net PnL.",
                },
                {
                    "role": "assistant",
                    "content": f"<think>Gross profit is 12 USDT minus fees.</think>Net PnL for scenario {i} is {11.78 - i * 0.002:.3f} USDT.",
                },
            ],
            "provenance": {"source_repo": "internal_trading_phase1", "domain": "trading", "created_ms": 1700000000000 + i},
        }
        for i in range(48)
    ]
    tok = VincentNeutralTokenizer.train([m["content"] for r in synth_corpus for m in r["messages"]], num_merges=128)
    ds_report = process_and_partition_stream(
        synth_corpus, tok, out_dir / "prepared_data", contamination_guard=guard, max_length=256
    )
    packed_train = PackedMemmapDataset(out_dir / "prepared_data" / "packed_train")

    # --- Workstream 1+3: Build 27-peer VincentNativeLM, graft wave, YaRN RoPE, EWC + Unified Training ---
    parent, _ = build_vincent_native_model(
        base_payloads,
        vocab_size=tok.vocab_size,
        d_model=32,
        num_heads=4,
        kv_latent_dim=16,
        num_layers=3,
        max_seq_len=256,
        use_int8_peer_weights=True,
    )
    probe_x = torch.as_tensor(packed_train[0]["input_ids"], dtype=torch.long).unsqueeze(0)
    probe_y = torch.as_tensor(packed_train[0]["labels"], dtype=torch.long).unsqueeze(0)

    expanded, graft_report = graft_progressive_wave(parent, wave_specs, wave_tensors, probe_x, probe_y)
    yarn_report = apply_yarn_rope_scaling(expanded, target_max_seq_len=1024, original_max_seq_len=256)
    mem_est = estimate_databricks_free_memory(expanded, micro_batch_size=2, seq_len=512, precision="bf16")

    ewc = OnlineDiagonalEWC(ewc_lambda=1.0)
    ewc_info = ewc.consolidate(expanded, [(probe_x, probe_y)])
    train_items = [packed_train[i] for i in range(len(packed_train))]
    trainer = UnifiedVincentTrainer(
        expanded,
        UnifiedTrainConfig(total_steps=6, micro_batch_size=2, grad_accum_steps=1, base_lr=3e-3, warmup_steps=2),
        ewc=ewc,
    )
    train_report = trainer.train_steps(train_items, pad_id=tok.pad_token_id)
    resume_meta = trainer.save_resumable_state(out_dir / "trainer_resume.pt")

    # --- Workstream 4: Independent 6-domain evaluation suite ---
    eval_report = evaluate_candidate(
        lambda prompt: expanded.generate(tok, prompt, max_new_tokens=16, temperature=0.0)["generated_text"],
        tasks=eval_tasks,
        training_texts_for_decontam=[m["content"] for r in synth_corpus for m in r["messages"]],
        model=expanded,
        peer_probe_ids=probe_x,
        peer_probe_labels=probe_y,
    )

    # --- Workstream 5: Save standalone checkpoint & run production readiness checks ---
    with tempfile.TemporaryDirectory(prefix="vincent-prod-check-") as tmp:
        ckpt_dir = Path(tmp) / "vincent-27peer-expanded"
        save_vincent_checkpoint(expanded, tok, ckpt_dir, extra_provenance={"synthetic_research_fixture": True})
        prod_report = run_production_readiness_checks(ckpt_dir)

    summary = {
        "schema": "vincent-gemini-research-suite-receipt-v1",
        "synthetic_weights_only": True,
        "baseline_live_ci_run_preserved": 49184897485,
        "workstream_1_fusion": {
            "peers_profiled": len(peers_meta),
            "plan_work_key": fusion_plan["work_key"],
            "graft_report": {k: v for k, v in graft_report.items() if k != "details"},
            "chunk_dedup": dedup_store.summary(),
            "loq_nf4_compression_ratio": round(loq["compression_ratio"], 2),
            "loq_nf4_distortion": loq_dist,
            "whitened_svd": wsvd_stats,
            "functional_expert_alignment": {
                "accepted": align_report["accepted_count"],
                "rejected": align_report["rejected_count"],
            },
        },
        "workstream_2_datasets": {
            "total_registered_datasets": ds29["total_datasets"],
            "phase_1_trading_finance_count": ds29["phase_1_trading_finance_count"],
            "phase_2_general_intelligence_count": ds29["phase_2_general_intelligence_count"],
            "streaming_pipeline": ds_report,
        },
        "workstream_3_training": {
            "yarn_rope": yarn_report,
            "databricks_free_memory_estimate": mem_est,
            "ewc_consolidation": ewc_info,
            "training_steps": train_report["steps_completed"],
            "ce_loss_reduced": train_report["ce_loss_reduced"],
            "resumable_checkpoint_sha256": resume_meta["sha256"],
        },
        "workstream_4_evaluation": {
            "contamination_clean": eval_report["contamination_clean"],
            "peer_retention_audit": eval_report["peer_retention_audit"],
            "acceptance_gates": eval_report["acceptance_gates"],
        },
        "workstream_5_production_readiness": prod_report,
    }
    (out_dir / "gemini_research_suite_receipt.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="/tmp/vincent_gemini_research")
    args = p.parse_args()
    print(json.dumps(run_all_five_workstreams(Path(args.out)), indent=2))
