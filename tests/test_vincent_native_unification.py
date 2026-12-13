import torch

from vincent.neural_fusion.vincent_native.alignment_and_compression import (
    dequantize_int8_per_channel,
    exact_deduplicate_peers,
    grassmann_subspace_audit,
    quantize_int8_per_channel,
)
from vincent.neural_fusion.vincent_native.architecture import (
    build_vincent_native_model,
    load_vincent_checkpoint,
)
from vincent.neural_fusion.vincent_native.functional_verification import (
    verify_checkpoint_roundtrip,
    verify_peer_functional_contributions,
)
from vincent.neural_fusion.vincent_native.rights_and_sources import (
    PeerTensorPayload,
    classify_license_text,
)
from vincent.neural_fusion.vincent_native.tokenizer import (
    VincentNeutralTokenizer,
    align_embedding_spaces_procrustes,
)
from vincent.neural_fusion.vincent_native.training_and_datasets import (
    build_29_dataset_readiness_ledger,
    run_trading_finetune_pilot,
)


def _synthetic_peers():
    g = torch.Generator().manual_seed(42)
    return [
        PeerTensorPayload(
            repo="peer/swiglu-a",
            revision="a" * 40,
            kind="swiglu_expert",
            quant_format="BF16",
            tensors={
                "gate_proj.weight": torch.randn(16, 24, generator=g) * 0.2,
                "up_proj.weight": torch.randn(16, 24, generator=g) * 0.2,
                "down_proj.weight": torch.randn(24, 16, generator=g) * 0.2,
            },
            source_hashes={"gate": "1" * 64},
            source_bytes=4096,
            rights={
                "resolution_category": "PERMISSIVE_CLEARED",
                "eligible_for_public_weight_redistribution": True,
            },
            metadata={},
        ),
        PeerTensorPayload(
            repo="peer/router-b",
            revision="b" * 40,
            kind="matrix_proj",
            quant_format="F32",
            tensors={"weight": torch.randn(12, 20, generator=g) * 0.2},
            source_hashes={"weight": "2" * 64},
            source_bytes=960,
            rights={
                "resolution_category": "PERMISSIVE_CLEARED",
                "eligible_for_public_weight_redistribution": True,
            },
            metadata={},
        ),
        PeerTensorPayload(
            repo="peer/norm-c",
            revision="c" * 40,
            kind="norm_spectral",
            quant_format="BF16",
            tensors={"norm_weight": torch.ones(20) + torch.randn(20, generator=g) * 0.1},
            source_hashes={"norm": "3" * 64},
            source_bytes=80,
            rights={
                "resolution_category": "CUSTOM_LICENSE_INDIVIDUALLY_LOGGED",
                "eligible_for_public_weight_redistribution": False,
            },
            metadata={},
        ),
    ]


def test_neutral_tokenizer_roundtrip_masking_and_procrustes(tmp_path):
    texts = [
        "Net PnL = 12.50 - 2.00 = 10.50 USDT (BTC/USDT 1h breakout).",
        "Risk per trade: 1.5% stop-loss, position sizing with fees 0.10%.",
        "Unicode test: alpha beta gamma delta -> 100% lossless!",
    ]
    tok = VincentNeutralTokenizer.train(texts, num_merges=64)
    for t in texts:
        assert tok.decode(tok.encode(t)) == t

    chat = [
        {"role": "user", "content": texts[0]},
        {"role": "assistant", "content": texts[1]},
    ]
    enc = tok.encode_chat(chat, max_length=256)
    assert enc is not None
    assert enc["labels"][: enc["prompt_tokens"]] == [-100] * enc["prompt_tokens"]
    assert enc["labels"][enc["prompt_tokens"] :] == enc["input_ids"][enc["prompt_tokens"] :]

    path = tmp_path / "tokenizer.json"
    tok.save(path)
    reloaded = VincentNeutralTokenizer.load(path)
    assert reloaded.sha256() == tok.sha256()
    assert reloaded.encode(texts[2]) == tok.encode(texts[2])

    a = torch.randn(16, 8)
    q_true, _ = torch.linalg.qr(torch.randn(8, 8))
    b = a @ q_true
    q_est, residual = align_embedding_spaces_procrustes(a, b)
    assert residual < 1e-4
    assert torch.allclose(a @ q_est, b, atol=1e-4)


def test_quantization_exact_dedup_and_license_resolution():
    w = torch.randn(16, 32)
    q, s, info = quantize_int8_per_channel(w)
    recon = dequantize_int8_per_channel(q, s)
    assert info["rel_l2_error"] < 0.02
    assert torch.allclose(w, recon, atol=0.05)

    peers = _synthetic_peers()
    dedup = exact_deduplicate_peers(peers)
    assert dedup["exact_duplicate_count"] == 0
    assert dedup["approximate_auto_pruning_performed"] is False

    perm = classify_license_text("org/model", "apache-2.0", "", "")
    assert perm["eligible_for_public_weight_redistribution"] is True
    mod_mit = classify_license_text(
        "moonshotai/Kimi-K3",
        "other",
        "Modified MIT License 100,000,000 monthly active users",
        "",
    )
    assert mod_mit["resolution_category"] == "MODIFIED_MIT_COMMERCIAL_THRESHOLD"
    assert mod_mit["eligible_for_local_unification"] is True
    assert mod_mit["eligible_for_public_weight_redistribution"] is False


def test_vincent_native_end_to_end_functional_checkpoint_and_pilot(tmp_path):
    peers = _synthetic_peers()
    corpus = [
        {
            "id": f"row-{i}",
            "messages": [
                {
                    "role": "user",
                    "content": f"Compute net PnL for trade {i}: gross {10 + i} USDT, fee 1 USDT.",
                },
                {
                    "role": "assistant",
                    "content": f"Net PnL is {9 + i} USDT after 1 USDT fee.",
                },
            ],
            "provenance": {
                "split": "train" if i < 16 else "validation",
                "source_kind": "verified_real_reference" if i % 2 == 0 else "synthetic_reference",
            },
        }
        for i in range(24)
    ]
    tok = VincentNeutralTokenizer.train(
        [m["content"] for r in corpus if r["provenance"]["split"] == "train" for m in r["messages"]], num_merges=48
    )
    model, build_report = build_vincent_native_model(
        peers,
        vocab_size=tok.vocab_size,
        d_model=32,
        num_heads=4,
        kv_latent_dim=16,
        num_layers=3,
        max_seq_len=128,
        use_int8_peer_weights=True,
    )
    assert model.config["source_backbone"] is None
    assert build_report["peer_count"] == 3

    enc = [tok.encode_chat(r["messages"], max_length=128) for r in corpus[:2]]
    max_t = max(len(e["input_ids"]) for e in enc)
    x = torch.full((2, max_t), tok.pad_token_id, dtype=torch.long)
    y = torch.full((2, max_t), -100, dtype=torch.long)
    for i, e in enumerate(enc):
        x[i, : len(e["input_ids"])] = torch.tensor(e["input_ids"])
        y[i, : len(e["labels"])] = torch.tensor(e["labels"])

    func = verify_peer_functional_contributions(model, x, y)
    assert func["peer_count_verified"] == 3
    assert func["min_logit_kl_divergence"] > 0.0
    assert func["collapsed_duplicate_peer_behaviors"] == 0
    assert func["frontier_intelligence_claimed"] is False

    g_audit = grassmann_subspace_audit({p.repo: p.in_bridge.weight for _, p in model.iter_peers()})
    assert g_audit["pairs_checked"] >= 1 and g_audit["geometric_only"] is True

    pilot = run_trading_finetune_pilot(model, tok, corpus, steps=6, batch_size=2, max_length=128, lr=5e-3)
    assert pilot["train_loss_reduced"] is True
    assert pilot["general_phase_locked"] is True
    assert pilot["heldout_eval_examples"] == 8
    assert pilot["exact_normalized_train_validation_overlap"] == 0

    ckpt_dir = tmp_path / "vincent-ckpt"
    rt = verify_checkpoint_roundtrip(model, tok, ckpt_dir, x)
    assert rt["reload_exact_equal"] is True
    assert rt["reload_max_abs_error"] == 0.0
    assert rt["standalone_generation_probe"]["generated_tokens"] >= 1

    restored, _, _ = load_vincent_checkpoint(ckpt_dir)
    assert restored.peer_ids == model.peer_ids

    ledger = build_29_dataset_readiness_ledger()
    assert ledger["total_datasets"] == 29
    assert ledger["general_phase_locked"] is True
