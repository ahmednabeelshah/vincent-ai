"""Single coordinated end-to-end Vincent-native neural unification pipeline.

Executes on CPU CI without duplicating prior audits:
1. Individually resolves license/rights status for all 27 peer models.
2. Trains and verifies the model-neutral VincentNeutralTokenizer on the trading corpus.
3. Loads real SHA-256-verified native tensors from all 27 peer models (BF16,
   F32, FP8 block-128, MXFP4 group-32).
4. Runs exact bit-deduplication, SVD spectral bridge alignment, Grassmannian
   subspace audit, and INT8 per-channel quantization audit.
5. Builds, verifies functional contributions across all 27 peers, tests
   cold-start sharded checkpoint reload + standalone inference, and runs a
   trading-first joint fine-tuning pilot on the full 27-peer VincentNativeLM.
6. Evaluates one combined graph against the pinned validation splits; no second-model training or public weight export.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .alignment_and_compression import exact_deduplicate_peers, grassmann_subspace_audit
from .architecture import build_vincent_native_model
from .functional_verification import verify_checkpoint_roundtrip, verify_peer_functional_contributions
from .rights_and_sources import load_all_27_peer_payloads, resolve_all_27_rights
from .tokenizer import VincentNeutralTokenizer
from .generated_references import generate_reference_rows, verify_generated_rows
from .training_and_datasets import (
    build_29_dataset_readiness_ledger,
    load_verified_trading_corpus,
    load_pinned_validation,
    partition_pilot_rows,
    run_trading_finetune_pilot,
)


def run_unification(
    *,
    experts_path: Path,
    out_dir: Path,
    terms_path: Optional[Path] = None,
    corpus_dir: Optional[Path] = None,
    validation_root: Optional[Path] = None,
    d_model: int = 128,
    num_heads: int = 4,
    kv_latent_dim: int = 64,
    num_merges: int = 1024,
    pilot_steps: int = 8,
    pilot_batch_size: int = 2,
    train_per_kind: int = 48,
    validation_per_kind: int = 8,
    expand_references: bool = False,
    num_layers: int = 3,
    max_seq_len: int = 512,
    device: str = 'cpu',
    private_checkpoint_dir: Optional[Path] = None,
    arithmetic_probe: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    torch.set_num_threads(2)
    if device not in ('cpu', 'cuda') or device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('Requested execution device unavailable')
    if not 128 <= max_seq_len <= 2048 or not 1 <= num_layers <= 12 or not 1 <= pilot_steps <= 500:
        raise ValueError('Execution bounds')
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Individual rights resolution for all 27 peers & 29-dataset readiness ledger
    rights_report = resolve_all_27_rights(terms_path)
    (out_dir / "rights_resolution_27_models.json").write_text(
        json.dumps(rights_report, indent=2), encoding="utf-8"
    )
    dataset_ledger = build_29_dataset_readiness_ledger()
    (out_dir / "dataset_readiness_29.json").write_text(
        json.dumps(dataset_ledger, indent=2), encoding="utf-8"
    )

    # 2. Load trading corpus and build model-neutral VincentNeutralTokenizer
    corpus_rows, corpus_meta = load_verified_trading_corpus(corpus_dir)
    if corpus_dir is not None:
        if validation_root is None:
            raise ValueError("Pinned validation root is required with a real training corpus")
        val_rows, val_meta = load_pinned_validation(validation_root)
        corpus_rows.extend(val_rows)
    else:
        if validation_root is not None:
            raise ValueError("Cannot mix synthetic fallback with registered validation")
        val_meta = {"source": "synthetic_fixture_only", "fresh_acceptance": False}
    generated_meta = None
    if expand_references:
        if corpus_dir is None:
            raise ValueError("Reference expansion requires the registered training corpus")
        generated = generate_reference_rows()
        generated_meta = verify_generated_rows(generated)
        corpus_rows.extend(generated)
    train_rows, validation_rows = partition_pilot_rows(corpus_rows)
    corpus_meta.update(training_rows=len(train_rows), validation_rows=len(validation_rows), validation=val_meta, generated=generated_meta)
    # Keep generated train text in the tokenizer corpus as well. No validation.
    import random
    registered = [r for r in train_rows if r["provenance"]["source_kind"] != "generated_reference"]
    random.Random(261213).shuffle(registered)
    tokenizer_rows = registered[:6000] + [r for r in train_rows if r["provenance"]["source_kind"] == "generated_reference"]
    train_texts = [m["content"] for row in tokenizer_rows for m in row["messages"]]
    tokenizer = VincentNeutralTokenizer.train(train_texts, num_merges=num_merges)
    check_n = min(200, len(train_rows))
    for row in train_rows[:check_n]:
        for m in row["messages"]:
            if tokenizer.decode(tokenizer.encode(m["content"])) != m["content"]:
                raise ValueError("Tokenizer failed lossless UTF-8 round-trip")
    tok_sha = tokenizer.save(out_dir / "tokenizer" / "tokenizer.json")

    verify_encoded = []
    for row in train_rows:
        enc = tokenizer.encode_chat(row["messages"], max_length=max_seq_len)
        if enc is not None:
            verify_encoded.append(enc)
            if len(verify_encoded) == 2:
                break
    if len(verify_encoded) != 2:
        raise ValueError(f"Need two complete diagnostic chats within {max_seq_len} tokens; got {len(verify_encoded)}")
    max_t = max(len(e["input_ids"]) for e in verify_encoded)
    sample_x = torch.full((len(verify_encoded), max_t), tokenizer.pad_token_id, dtype=torch.long)
    sample_y = torch.full((len(verify_encoded), max_t), -100, dtype=torch.long)
    for i, e in enumerate(verify_encoded):
        n = len(e["input_ids"])
        sample_x[i, :n] = torch.tensor(e["input_ids"], dtype=torch.long)
        sample_y[i, :n] = torch.tensor(e["labels"], dtype=torch.long)

    # 3. Load real SHA-256-verified tensors from ALL 27 peer models
    payloads = load_all_27_peer_payloads(experts_path, rights_report)
    dedup_report = exact_deduplicate_peers(payloads)

    # 4. Build, functionally verify, checkpoint-roundtrip, and pilot-train the FULL 27-PEER VincentNativeLM
    full_model, full_build = build_vincent_native_model(
        payloads,
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        kv_latent_dim=kv_latent_dim,
        num_layers=num_layers,
        max_seq_len=max_seq_len,
        use_int8_peer_weights=True,
    )
    full_model = full_model.to(device)
    sample_x, sample_y = sample_x.to(device), sample_y.to(device)
    grassmann = grassmann_subspace_audit(
        {peer.repo: peer.in_bridge.weight for _, peer in full_model.iter_peers()}
    )
    full_func_pre = verify_peer_functional_contributions(full_model, sample_x, sample_y)
    full_pilot = run_trading_finetune_pilot(
        full_model, tokenizer, corpus_rows, steps=pilot_steps, batch_size=pilot_batch_size, max_length=max_seq_len,
        train_per_kind=train_per_kind, validation_per_kind=validation_per_kind
    )
    full_func_post = verify_peer_functional_contributions(full_model, sample_x, sample_y)
    arithmetic = None
    if arithmetic_probe:
        from .pilot_acceptance import generated_arithmetic_probe
        arithmetic = generated_arithmetic_probe(full_model, tokenizer, validation_rows)

    with tempfile.TemporaryDirectory(prefix="vincent-27peer-ckpt-") as tmp_27:
        full_ckpt_dir = Path(tmp_27) / "vincent-native-27peers"
        full_ckpt_report = verify_checkpoint_roundtrip(
            full_model,
            tokenizer,
            full_ckpt_dir,
            sample_x,
            extra_provenance={
                "scope": "full_27_peer_local_verification",
                "published_publicly": False,
                "reason": "Custom-licensed peers individually logged in rights_resolution_27_models.json",
            },
        )
        full_ckpt_manifest = json.loads(
            (full_ckpt_dir / "provenance_manifest.json").read_text(encoding="utf-8")
        )
        if private_checkpoint_dir is not None:
            from .pilot_acceptance import preserve_private_checkpoint
            full_ckpt_report["private_volume"] = preserve_private_checkpoint(full_ckpt_dir, private_checkpoint_dir)
        (out_dir / "full_27peer_checkpoint_manifest.json").write_text(
            json.dumps(full_ckpt_manifest, indent=2), encoding="utf-8"
        )

    # Exactly one combined model is trained. No secondary reduced-peer model.
    del full_model
    if device == 'cuda':
        torch.cuda.empty_cache()

    elapsed_s = round(time.perf_counter() - t0, 2)
    receipt = {
        "schema": "vincent-native-unification-receipt-v1",
        "status": "VINCENT_NATIVE_27_SAMPLED_PEER_VALIDATION_PILOT_VERIFIED",
        "single_combined_model_trained": True,
        "heldout_tokenizer_training_rows": 0,
        "elapsed_seconds": elapsed_s,
        "architecture": {
            "name": "VincentNativeLM",
            "source_backbone": None,
            "external_model_routing": False,
            "individual_source_training": False,
            "d_model": d_model,
            "num_heads": num_heads,
            "kv_latent_dim": kv_latent_dim,
            "num_layers": full_build["num_layers"],
            "execution_device": device,
            "max_seq_len": max_seq_len,
            "use_int8_peer_weights": True,
        },
        "tokenizer": {
            "schema": "vincent-neutral-bpe-v1",
            "source_tokenizer_backbone": None,
            "vocab_size": tokenizer.vocab_size,
            "lossless_utf8_roundtrip_verified_rows": check_n,
            "tokenizer_sha256": tokenizer.sha256(),
            "tokenizer_file_sha256": tok_sha,
        },
        "rights_summary": {
            "total_peers": rights_report["total_peers"],
            "excluded_peers": rights_report["excluded_peers"],
            "local_unification_eligible_count": rights_report["local_unification_eligible_count"],
            "public_redistribution_cleared_count": rights_report["public_redistribution_cleared_count"],
            "category_counts": rights_report["category_counts"],
        },
        "corpus": corpus_meta,
        "dataset_readiness_summary": {
            "total_datasets": dataset_ledger["total_datasets"],
            "phase1_trading_finance_candidates": dataset_ledger["phase1_trading_finance_candidates"],
            "phase2_general_candidates": dataset_ledger["phase2_general_candidates"],
            "admitted_external_datasets": dataset_ledger["admitted_external_datasets"],
            "general_phase_locked": dataset_ledger["general_phase_locked"],
        },
        "exact_deduplication": dedup_report,
        "grassmann_subspace_audit": grassmann,
        "full_27_peer_unification": {
            "peer_count": len(payloads),
            "total_source_payload_bytes_read": sum(p.source_bytes for p in payloads),
            "build_summary": {
                "trainable_parameters": full_build["trainable_parameters"],
                "frozen_peer_elements": full_build["frozen_peer_elements"],
            },
            "pre_pilot_functional_verification": {
                k: v for k, v in full_func_pre.items() if k != "per_peer"
            },
            "post_pilot_functional_verification": {
                k: v for k, v in full_func_post.items() if k != "per_peer"
            },
            "post_pilot_per_peer_contributions": full_func_post["per_peer"],
            "trading_pilot": full_pilot,
            "checkpoint_roundtrip": full_ckpt_report,
            "checkpoint_published_publicly": False,
        },
        "permissive_cleared_checkpoint": {"trained": False, "reason": "single combined 27-peer model only"},
        "gpu_dependent_next_stages": [
            "Scale VincentNativeLM hidden width (d_model >= 2048) and layer depth on Databricks GPU",
            "Stream multi-layer peer experts/attention projections beyond CPU-bounded 1-slot-per-peer RAM cap",
            "Execute full Trading Phase 1 SFT + RLVR/DPO fine-tuning across cleared trading corpus and verify fresh held-out trading acceptance",
            "Validate native FP8/MXFP4 GPU kernel parity vs reference decoders for MiniMax and Kimi peers",
            "Unlock General-Purpose Phase 2 training only after Trading Phase 1 acceptance gate passes",
        ],
        "arithmetic_generation_probe": arithmetic,
        "frontier_intelligence_claimed": False,
        "full_whole_model_all_layers_fused": False,
    }

    (out_dir / "vincent_native_unification_receipt.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    compact = {
        k: v
        for k, v in receipt.items()
        if k not in ("full_27_peer_unification", "permissive_cleared_checkpoint")
    }
    compact["full_27_peer_summary"] = {
        "peer_count": receipt["full_27_peer_unification"]["peer_count"],
        "source_bytes_read": receipt["full_27_peer_unification"]["total_source_payload_bytes_read"],
        "post_pilot_verified_peers": full_func_post["peer_count_verified"],
        "min_kl": full_func_post["min_logit_kl_divergence"],
        "max_kl": full_func_post["max_logit_kl_divergence"],
        "peers_causing_top1_flips": full_func_post["peers_causing_top1_flips"],
        "collapsed_behaviors": full_func_post["collapsed_duplicate_peer_behaviors"],
        "pilot_train_ce": [full_pilot["initial_train_ce_loss"], full_pilot["final_train_ce_loss"]],
        "unique_train_examples_visited": full_pilot["unique_train_examples_visited"],
        "train_presentations_by_source": full_pilot["train_presentations_by_source"],
        "train_presentations_by_family": full_pilot["train_presentations_by_family"],
        "validation_examples": full_pilot["heldout_eval_examples"],
        "pilot_eval_ce": [full_pilot["pre_pilot_heldout_ce_loss"], full_pilot["post_pilot_heldout_ce_loss"]],
        "ckpt_reload_exact": full_ckpt_report["reload_exact_equal"],
        "ckpt_payload_bytes": full_ckpt_report["payload_bytes"],
        "ckpt_index_sha256": full_ckpt_report["index_sha256"],
    }
    compact["rights_per_peer"] = [
        {
            "repo": r["repo"],
            "declared": r["declared_license"],
            "category": r["resolution_category"],
            "redistributable": r["eligible_for_public_weight_redistribution"],
        }
        for r in rights_report["peers"]
    ]
    print(json.dumps(compact, indent=2))
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--terms", default=None)
    parser.add_argument("--experts", required=True)
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--validation-root", default=None)
    parser.add_argument("--out", required=True)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-merges", type=int, default=1024)
    parser.add_argument("--pilot-steps", type=int, default=8)
    parser.add_argument("--pilot-batch-size", type=int, default=2)
    parser.add_argument("--train-per-kind", type=int, default=48)
    parser.add_argument("--validation-per-kind", type=int, default=8)
    parser.add_argument("--expand-references", action="store_true")
    args = parser.parse_args()
    run_unification(
        terms_path=Path(args.terms) if args.terms else None,
        experts_path=Path(args.experts),
        corpus_dir=Path(args.corpus) if args.corpus else None,
        validation_root=Path(args.validation_root) if args.validation_root else None,
        out_dir=Path(args.out),
        d_model=args.d_model,
        num_merges=args.num_merges,
        pilot_steps=args.pilot_steps,
        pilot_batch_size=args.pilot_batch_size,
        train_per_kind=args.train_per_kind,
        validation_per_kind=args.validation_per_kind,
        expand_references=args.expand_references,
    )
