# Databricks notebook source
"""GPU-scale Vincent-native 27-peer unification and Trading Phase 1 training notebook.

Designed for reviewed Databricks GPU execution via ChatGPT / Databricks MCP.
Supports --dry-run preflight and bounded GPU execution without modifying main
or Rupaiyya. General-Purpose Phase 2 remains locked until fresh held-out trading
acceptance passes.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


def build_gpu_plan(
    *,
    d_model: int = 2048,
    num_heads: int = 16,
    kv_latent_dim: int = 512,
    num_layers: int = 12,
    max_seq_len: int = 2048,
    batch_size: int = 4,
    grad_accum: int = 8,
    max_steps: int = 500,
    output_volume: str = "/Volumes/account1_data/default/vincent_native_gpu",
) -> dict:
    return {
        "schema": "vincent-native-gpu-unification-plan-v1",
        "source_backbone": None,
        "external_model_routing": False,
        "peer_models_retained": 27,
        "datasets_retained": 29,
        "target_phase": "PHASE_1_TRADING_SPECIALIZATION",
        "general_phase_locked": True,
        "architecture": {
            "name": "VincentNativeLM",
            "d_model": d_model,
            "num_heads": num_heads,
            "kv_latent_dim": kv_latent_dim,
            "num_layers": num_layers,
            "max_seq_len": max_seq_len,
            "peer_weight_storage": "bf16_or_int8_per_channel",
            "peer_alignment": "svd_spectral_subspace_with_trainable_bridges_and_router",
        },
        "gpu_required_verifications": [
            "Native FP8 E4M3 block-128 GPU kernel parity vs reference CPU decoder (MiniMax M2/M2.1/M2.5)",
            "Native MXFP4 E2M1/E8M0 group-32 GPU kernel parity vs reference CPU decoder (Kimi K3/K3.1-Pro)",
            "Multi-layer peer tensor streaming across all 27 peers with exact SHA-256 verification",
            "Per-peer functional ablation (logit KL divergence, top-1 flip rate, behavioral distinctness) at GPU width",
            "Full Trading Phase 1 joint SFT on 30,509 repaired reference rows + fresh held-out trading acceptance gate",
            "Transactional sharded safetensors checkpoint export to Unity Catalog Volume with cold-start reload parity",
        ],
        "bounded_training_config": {
            "micro_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "max_steps": max_steps,
            "optimizer": "AdamW",
            "precision": "bf16",
            "output_volume": output_volume,
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Emit verified GPU plan and hardware probe only")
    parser.add_argument("--experts", default=None, help="Path to verified expert-chunks.json artifact")
    parser.add_argument("--corpus", default=None, help="Path to repaired-reference-corpus directory")
    parser.add_argument("--validation-root", default=None, help="Root of the original pinned validation data tree")
    parser.add_argument("--terms", default=None, help="Path to fusion-preparation-terms receipt.json")
    parser.add_argument("--out", default="/tmp/vincent_native_gpu_out")
    parser.add_argument("--d-model", type=int, default=2048)
    parser.add_argument("--num-merges", type=int, default=8192)
    parser.add_argument("--pilot-steps", type=int, default=64)
    parser.add_argument("--pilot-batch-size", type=int, default=2)
    parser.add_argument("--train-per-kind", type=int, default=128)
    parser.add_argument("--validation-per-kind", type=int, default=32)
    args = parser.parse_args(argv)

    plan = build_gpu_plan(d_model=args.d_model, max_steps=args.pilot_steps)
    # This is a sampled-peer FP32 CUDA pilot, not native FP8/MXFP4 or full BF16 SFT.
    plan["bounded_training_config"]["precision"] = "fp32_pilot"
    plan["bounded_training_config"]["micro_batch_size"] = args.pilot_batch_size
    plan["bounded_training_config"]["gradient_accumulation_steps"] = 1
    gpu_info = {"cuda_available": False, "device_count": 0, "devices": []}
    try:
        import torch

        gpu_info["cuda_available"] = bool(torch.cuda.is_available())
        gpu_info["device_count"] = int(torch.cuda.device_count()) if gpu_info["cuda_available"] else 0
        if gpu_info["cuda_available"]:
            gpu_info["devices"] = [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "total_memory_gb": round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2),
                }
                for i in range(gpu_info["device_count"])
            ]
    except Exception as exc:
        gpu_info["torch_error"] = f"{type(exc).__name__}: {exc}"

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.dry_run:
        report = {"status": "DRY_RUN_GPU_PLAN_READY", "gpu": gpu_info, "plan": plan}
        (out_dir / "gpu_plan_receipt.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return 0

    if not args.experts or not args.corpus or not args.terms or not args.validation_root:
        raise RuntimeError("Execution requires exact reviewed expert, corpus, validation and terms artifacts")
    if not gpu_info["cuda_available"]:
        raise RuntimeError("GPU execution requested without CUDA device; use --dry-run on CPU")

    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from vincent.neural_fusion.vincent_native.unify_pipeline import run_unification

    receipt = run_unification(
        experts_path=Path(args.experts),
        out_dir=out_dir,
        terms_path=Path(args.terms) if args.terms else None,
        corpus_dir=Path(args.corpus) if args.corpus else None,
        validation_root=Path(args.validation_root),
        d_model=args.d_model,
        num_heads=16 if args.d_model >= 512 else 4,
        kv_latent_dim=min(512, args.d_model // 2),
        num_merges=args.num_merges,
        pilot_steps=args.pilot_steps,
        pilot_batch_size=args.pilot_batch_size,
        train_per_kind=args.train_per_kind,
        validation_per_kind=args.validation_per_kind,
        expand_references=True,
        num_layers=plan['architecture']['num_layers'],
        max_seq_len=plan['architecture']['max_seq_len'],
        device='cuda',
    )
    print(json.dumps({"status": receipt["status"], "gpu": gpu_info, "out": str(out_dir)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
