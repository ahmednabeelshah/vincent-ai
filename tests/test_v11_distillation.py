"""Adversarial & integration test suite for Vincent AI V11 multi-teacher distillation."""
from __future__ import annotations

import contextlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Sequence, Tuple

import torch

from vincent.neural_fusion.v11_distillation import (
    SparseStepDistribution,
    TeacherArtifact,
    TeacherSample,
    TeacherSpec,
    V11DistillationConfig,
    V11MultiTeacherDistiller,
    align_teacher_sample_to_student,
    build_verified_vocab_map,
    compute_artifact_sha256,
    evaluate_matched_controls,
    fuse_multi_teacher_targets,
    shuffle_teacher_targets,
    student_byte_spans,
    v11_distillation_loss,
    validate_teacher_artifact,
    verify_disjoint_splits,
)
from vincent.neural_fusion.vincent_native.architecture import (
    build_vincent_native_model,
    load_vincent_checkpoint,
    save_vincent_checkpoint,
)
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer


@contextlib.contextmanager
def _raises(exc_type, match: str = ""):
    try:
        yield
    except exc_type as exc:
        if match and match.lower() not in str(exc).lower():
            raise AssertionError(f"Expected {match!r} in {str(exc)!r}")
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised")


def _toy_model_and_tokenizer(seed: int = 11):
    texts = [
        "Net PnL equals gross profit minus trading fees.",
        "Calculate margin requirement and stop loss distance.",
        "Solve linear equation and check arithmetic sign.",
        "Unicode currency test: \u20b9500 profit after \u20b912 fee.",
    ]
    tok = VincentNeutralTokenizer.train(texts, num_merges=48)
    g = torch.Generator().manual_seed(seed)
    peers = [
        SimpleNamespace(
            repo=f"peer/model-{i:02d}",
            revision=f"{i:040x}",
            kind="swiglu_expert" if i == 0 else "matrix_proj",
            quant_format="F32",
            tensors=(
                {
                    "gate_proj.weight": torch.randn(12, 16, generator=g) * 0.15,
                    "up_proj.weight": torch.randn(12, 16, generator=g) * 0.15,
                    "down_proj.weight": torch.randn(16, 12, generator=g) * 0.15,
                }
                if i == 0
                else {"weight": torch.randn(12, 16, generator=g) * 0.15}
            ),
            source_hashes={"w": "a" * 64},
            rights={"resolution_category": "FIXTURE"},
        )
        for i in range(4)
    ]
    model, _ = build_vincent_native_model(
        peers,
        vocab_size=tok.vocab_size,
        d_model=16,
        num_heads=2,
        kv_latent_dim=8,
        num_layers=2,
        max_seq_len=128,
        use_int8_peer_weights=False,
        seed=seed,
    )
    return model, tok


def _make_word_teacher(
    teacher_id: str,
    repo: str,
    revision: str,
    rows: Sequence[Tuple[str, str, str, str]],
    *,
    style: str = "sentencepiece",
    confidence: float = 0.85,
    hidden_dim: int = 12,
    admitted: bool = True,
    seed: int = 1,
) -> TeacherArtifact:
    g = torch.Generator().manual_seed(seed)
    vocab: Dict[str, int] = {"<unk>": 0, "<eos>": 1}
    id_to_tok: Dict[int, str] = {0: "<unk>", 1: "<eos>"}

    def _split_tokens_with_spans(text: str) -> Tuple[List[str], List[Tuple[int, int]]]:
        toks: List[str] = []
        spans: List[Tuple[int, int]] = []
        raw_bytes = text.encode("utf-8")
        if style == "sentencepiece":
            cursor = 0
            for idx, part in enumerate(text.split(" ")):
                piece = (" " + part) if idx > 0 else part
                if not piece:
                    continue
                b = piece.encode("utf-8")
                toks.append(("\u2581" + part) if idx > 0 else part)
                spans.append((cursor, cursor + len(b)))
                cursor += len(b)
            assert cursor == len(raw_bytes)
        else:
            cursor = 0
            i = 0
            while i < len(text):
                chunk = text[i : i + 2]
                b = chunk.encode("utf-8")
                toks.append(chunk.replace(" ", "\u0120"))
                spans.append((cursor, cursor + len(b)))
                cursor += len(b)
                i += 2
            assert cursor == len(raw_bytes)
        return toks, spans

    for _, _, _, resp in rows:
        toks, _ = _split_tokens_with_spans(resp)
        for t in toks:
            if t not in vocab:
                idx = len(vocab)
                vocab[t] = idx
                id_to_tok[idx] = t

    vocab_size = len(vocab)
    alt_tid = max(2, vocab_size - 1)
    samples: List[TeacherSample] = []
    for sid, split, prompt, resp in rows:
        toks, spans = _split_tokens_with_spans(resp)
        dists: List[SparseStepDistribution] = []
        for t in toks:
            true_id = vocab[t]
            other_id = alt_tid if alt_tid != true_id else (2 if vocab_size > 2 else 0)
            if other_id != true_id:
                rem = round(1.0 - confidence, 6)
                dists.append(SparseStepDistribution((true_id, other_id), (confidence, rem)))
            else:
                dists.append(SparseStepDistribution((true_id,), (1.0,)))
        feat = tuple(float(v) for v in torch.randn(hidden_dim, generator=g).tolist())
        samples.append(
            TeacherSample(
                sample_id=sid,
                prompt=prompt,
                target_response=resp,
                split=split,
                teacher_byte_spans=tuple(spans),
                step_distributions=tuple(dists),
                expected_answer=resp,
                pooled_feature=feat,
            )
        )

    spec = TeacherSpec(
        teacher_id=teacher_id,
        repo=repo,
        revision=revision,
        admitted=admitted,
        vocab_size=vocab_size,
        tokenizer_sha256="b" * 64,
        id_to_token=id_to_tok,
        hidden_dim=hidden_dim,
        whitespace_style=style,
    )
    sha = compute_artifact_sha256(spec, samples)
    return TeacherArtifact(spec=spec, samples=tuple(samples), artifact_sha256=sha)


def test_cross_tokenizer_byte_span_alignment_and_unicode_mass_conservation():
    _, tok = _toy_model_and_tokenizer()
    text = "Profit \u20b9500 minus fee \u20b912."
    ids, spans = student_byte_spans(tok, text)
    assert spans[0][0] == 0 and spans[-1][1] == len(text.encode("utf-8"))
    assert len(ids) == len(spans)

    art_spm = _make_word_teacher(
        "t_spm", "org/spm", "1" * 40, [("u1", "train", "Compute net profit.", text)], style="sentencepiece"
    )
    vmap = build_verified_vocab_map(tok, art_spm.spec)
    assert vmap.coverage_ratio > 0.5
    aligned = align_teacher_sample_to_student(tok, art_spm.samples[0], vmap, max_seq_len=128)
    assert aligned is not None and aligned["audit"]["active_kd_positions"] >= 3
    for info in aligned["aligned_positions"].values():
        assert abs(sum(info["probs"].values()) - 1.0) < 1e-6

    bad_spec = TeacherSpec(
        teacher_id="t_unmapped",
        repo="org/unmapped",
        revision="2" * 40,
        admitted=True,
        vocab_size=4,
        tokenizer_sha256="c" * 64,
        id_to_token={0: "<|s0|>", 1: "<|s1|>", 2: "<|s2|>", 3: "<|s3|>"},
    )
    bad_vmap = build_verified_vocab_map(tok, bad_spec)
    bad_sample = TeacherSample(
        sample_id="bad1",
        prompt="Compute net profit.",
        target_response=text,
        split="train",
        teacher_byte_spans=((0, len(text.encode("utf-8"))),),
        step_distributions=(SparseStepDistribution((0, 1), (0.6, 0.4)),),
    )
    aligned_bad = align_teacher_sample_to_student(tok, bad_sample, bad_vmap, max_seq_len=128, min_mapped_mass=0.5)
    assert aligned_bad is not None and aligned_bad["audit"]["active_kd_positions"] == 0
    assert aligned_bad["audit"]["low_mass_masked_steps"] == 1


def test_adversarial_provenance_tampering_and_byte_cap_rejection():
    rows = [("s1", "train", "What is 5 + 7?", "ANSWER: 12")]
    unadmitted = _make_word_teacher("t1", "org/t1", "1" * 40, rows, admitted=False)
    with _raises(PermissionError):
        validate_teacher_artifact(unadmitted)

    valid = _make_word_teacher("t1", "org/t1", "1" * 40, rows, admitted=True)
    tampered = TeacherArtifact(spec=valid.spec, samples=valid.samples, artifact_sha256="0" * 64)
    with _raises(ValueError, "sha-256 mismatch"):
        validate_teacher_artifact(tampered)

    with _raises(ValueError, "byte cap"):
        validate_teacher_artifact(valid, max_artifact_bytes=8)

    bad_span_sample = TeacherSample(
        sample_id="s1",
        prompt="What is 5 + 7?",
        target_response="ANSWER: 12",
        split="train",
        teacher_byte_spans=((0, 4), (5, 10)),
        step_distributions=(SparseStepDistribution((0,), (1.0,)), SparseStepDistribution((1,), (1.0,))),
    )
    bad_art = TeacherArtifact(
        spec=valid.spec,
        samples=(bad_span_sample,),
        artifact_sha256=compute_artifact_sha256(valid.spec, (bad_span_sample,)),
    )
    with _raises(ValueError, "non-contiguous"):
        validate_teacher_artifact(bad_art)


def test_adversarial_data_leakage_exact_and_ngram_blocked():
    _, tok = _toy_model_and_tokenizer()
    cfg = V11DistillationConfig(ngram_leak_n=5)
    rows_exact = [
        ("tr1", "train", "Calculate exact net PnL after trading fees!", "ANSWER: 10"),
        ("ho1", "heldout", "  calculate exact net pnl after trading fees  ", "ANSWER: 10"),
    ]
    art = _make_word_teacher("t1", "org/t1", "1" * 40, rows_exact)
    exs, _ = fuse_multi_teacher_targets(tok, [art], config=cfg)
    with _raises(ValueError, "data leakage"):
        verify_disjoint_splits([exs[0]], [], [exs[1]], ngram_n=5)

    rows_ngram = [
        ("rp1", "replay", "Prefix context: alpha beta gamma delta epsilon extra tail.", "ANSWER: 1"),
        ("ho2", "heldout", "Fresh wrapper: alpha beta gamma delta epsilon different end.", "ANSWER: 2"),
    ]
    art2 = _make_word_teacher("t1", "org/t1", "1" * 40, rows_ngram)
    exs2, _ = fuse_multi_teacher_targets(tok, [art2], config=cfg)
    with _raises(ValueError, "data leakage"):
        verify_disjoint_splits([], [exs2[0]], [exs2[1]], ngram_n=5)


def test_multi_teacher_consensus_damping_and_shuffled_control():
    _, tok = _toy_model_and_tokenizer()
    rows = [
        ("e1", "train", "Alpha trade calculation one.", "Net profit ten"),
        ("e2", "train", "Beta margin calculation two.", "Margin fifty"),
        ("e3", "train", "Gamma drawdown calculation three.", "Drawdown two"),
    ]
    t_a = _make_word_teacher("ta", "org/a", "a" * 40, rows, style="sentencepiece", confidence=0.92, seed=1)
    t_b = _make_word_teacher("tb", "org/b", "b" * 40, rows, style="sentencepiece", confidence=0.92, seed=2)
    cfg = V11DistillationConfig(disagreement_beta=2.0)
    agree_exs, agree_audit = fuse_multi_teacher_targets(tok, [t_a, t_b], config=cfg)

    disagree_samples = []
    for s in t_b.samples:
        flipped = tuple(
            SparseStepDistribution(tuple(reversed(d.token_ids)), (0.95, 0.05) if len(d.token_ids) == 2 else (1.0,))
            for d in s.step_distributions
        )
        disagree_samples.append(
            TeacherSample(
                sample_id=s.sample_id,
                prompt=s.prompt,
                target_response=s.target_response,
                split=s.split,
                teacher_byte_spans=s.teacher_byte_spans,
                step_distributions=flipped,
                pooled_feature=s.pooled_feature,
            )
        )
    t_conflict = TeacherArtifact(
        spec=t_b.spec,
        samples=tuple(disagree_samples),
        artifact_sha256=compute_artifact_sha256(t_b.spec, disagree_samples),
    )
    conflict_exs, conflict_audit = fuse_multi_teacher_targets(tok, [t_a, t_conflict], config=cfg)

    assert conflict_audit["mean_teacher_jsd"] > agree_audit["mean_teacher_jsd"] + 0.1
    assert sum(conflict_exs[0].kd_weights) < sum(agree_exs[0].kd_weights)

    shuf = shuffle_teacher_targets(agree_exs, seed=99)
    assert len(shuf) == len(agree_exs)
    assert any(shuf[i].kd_ids != agree_exs[i].kd_ids for i in range(len(agree_exs)))


def test_nan_guards_and_nonfinite_gradient_rollback():
    model, tok = _toy_model_and_tokenizer()
    cfg = V11DistillationConfig(steps=3, batch_size=2)

    x = torch.randint(0, tok.vocab_size, (2, 10))
    out = model(x)
    all_ignored = torch.full((2, 10), -100, dtype=torch.long)
    kd_ids = torch.zeros((2, 9, 4), dtype=torch.long)
    kd_probs = torch.zeros((2, 9, 4), dtype=torch.float32)
    kd_weights = torch.zeros((2, 9), dtype=torch.float32)
    with _raises(ValueError, "zero supervised tokens"):
        v11_distillation_loss(out, all_ignored, kd_ids, kd_probs, kd_weights, config=cfg)

    valid_labels = x.clone()
    valid_labels[:, :3] = -100
    loss, m = v11_distillation_loss(out, valid_labels, kd_ids, kd_probs, kd_weights, config=cfg)
    assert torch.isfinite(loss) and m["kd_kl"] == 0.0

    rows = [
        ("r1", "train", "Alpha trade one.", "Net PnL 10"),
        ("r2", "train", "Beta trade two.", "Net PnL 20"),
    ]
    art = _make_word_teacher("t1", "org/t1", "1" * 40, rows)
    exs, _ = fuse_multi_teacher_targets(tok, [art], config=cfg)

    def inject_nan_grad(step: int, student: torch.nn.Module) -> None:
        if step == 1:
            student.lm_head.weight.grad.fill_(float("nan"))

    distiller = V11MultiTeacherDistiller(model, tok, cfg, teacher_dims={"t1": 12})
    trained, receipt = distiller.train(exs, step_hook=inject_nan_grad)
    assert receipt["skipped_nonfinite_steps"] == 1
    assert receipt["steps_applied"] == 2
    assert all(torch.isfinite(p).all() for p in trained.parameters())


def test_end_to_end_matched_controls_parent_immutability_and_checkpoint_reload():
    parent, tok = _toy_model_and_tokenizer(seed=21)
    parent_snapshot = {k: v.detach().clone() for k, v in parent.state_dict().items()}

    rows = [
        ("tr1", "train", "Compute net gain: gross 14 fee 2.", "Net gain is 12"),
        ("tr2", "train", "Compute net gain: gross 18 fee 3.", "Net gain is 15"),
        ("tr3", "train", "Compute net gain: gross 25 fee 5.", "Net gain is 20"),
        ("tr4", "train", "Compute net gain: gross 30 fee 4.", "Net gain is 26"),
        ("rp1", "replay", "Verify collateral buffer for futures.", "Buffer is 50 USDT"),
        ("rp2", "replay", "Check leverage limit policy.", "Max leverage 3x"),
        ("ho1", "heldout", "Fresh unseen trade: gross 40 fee 6.", "Net gain is 34"),
        ("ho2", "heldout", "Fresh unseen trade: gross 52 fee 7.", "Net gain is 45"),
    ]
    t1 = _make_word_teacher("t_spm", "org/peer-a", "a" * 40, rows, style="sentencepiece", confidence=0.90, hidden_dim=12, seed=10)
    t2 = _make_word_teacher("t_bpe", "org/peer-b", "b" * 40, rows, style="byte_bpe", confidence=0.88, hidden_dim=20, seed=20)

    cfg = V11DistillationConfig(
        steps=6,
        batch_size=2,
        max_seq_len=128,
        trunk_lr=2e-3,
        bridge_lr=4e-3,
        projector_lr=4e-3,
        warmup_steps=1,
        kd_weight=0.5,
        feature_weight=0.2,
        relational_weight=0.1,
        replay_ce_weight=0.5,
        replay_kl_weight=0.4,
        ngram_leak_n=5,
        device="cpu",
    )

    report = evaluate_matched_controls(parent, tok, [t1, t2], config=cfg, generate_answers=True)
    assert report["fusion_audit"]["teacher_count"] == 2
    assert report["fusion_audit"]["privileged_backbone"] is None
    assert report["leakage_audit"]["disjoint_verified"] is True
    assert report["training_receipts"]["multi_teacher_kd"]["skipped_nonfinite_steps"] == 0
    assert "kd_vs_sft" in report["paired_exact_answers"]
    assert "kd_vs_shuffled" in report["paired_exact_answers"]

    for k, v in parent.state_dict().items():
        assert torch.equal(parent_snapshot[k], v), f"Parent parameter mutated: {k}"

    cand = report["candidate_model"]
    try:
        import safetensors  # noqa: F401
        has_st = True
    except ImportError:
        has_st = False

    if has_st:
        with tempfile.TemporaryDirectory() as tmp:
            ckpt_dir = Path(tmp) / "vincent_v11_kd"
            save_vincent_checkpoint(cand, tok, ckpt_dir, extra_provenance={"stage": "v11_distillation_test"})
            restored, restored_tok, _ = load_vincent_checkpoint(ckpt_dir)
            probe = torch.tensor([restored_tok.encode("Fresh unseen trade: gross 40 fee 6.", add_bos=True)], dtype=torch.long)
            cand.eval()
            restored.eval()
            with torch.no_grad():
                assert torch.equal(cand(probe)["logits"], restored(probe)["logits"])

    if not torch.cuda.is_available():
        with _raises(ValueError, "cuda requested"):
            V11MultiTeacherDistiller(parent, tok, V11DistillationConfig(device="cuda"))


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS {name}")
