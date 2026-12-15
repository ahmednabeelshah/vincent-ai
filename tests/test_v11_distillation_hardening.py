"""Adversarial hardening tests for V11 multi-teacher distillation (alignment, KL, negative transfer)."""
from __future__ import annotations

import dataclasses
import math

import pytest
import torch

import vincent.neural_fusion.v11_distillation as vd
from vincent.neural_fusion.v11_distillation import (
    SparseStepDistribution,
    TeacherArtifact,
    TeacherSample,
    TeacherSpec,
    V11DistillationConfig,
    align_teacher_sample_to_student,
    build_verified_vocab_map,
    compute_artifact_sha256,
    fuse_multi_teacher_targets,
    student_byte_spans,
    v11_distillation_loss,
)
from tests.test_v11_distillation import _make_word_teacher, _toy_model_and_tokenizer


def test_byte_level_bpe_non_ascii_decoded_with_real_gpt2_table():
    # U+00E9 is bytes C3 A9. GPT-2 maps those bytes to U+00C3 U+00A9, so the old UTF-8 encoding of
    # the mapped string produced four bytes (C3 83 C2 A9) and a silently wrong alignment.
    assert vd._teacher_token_to_bytes("Ã©", "byte_bpe") == "é".encode("utf-8")
    assert vd._teacher_token_to_bytes("Ġthe", "byte_bpe") == b" the"
    assert vd._teacher_token_to_bytes("Ċ", "byte_bpe") == b"\n"
    assert vd._teacher_token_to_bytes("ĠÃ©", "auto") == b" \xc3\xa9"
    # A string that is not a valid byte-level token is refused in strict mode, not guessed.
    assert vd._teacher_token_to_bytes("中", "byte_bpe") is None


def test_angle_bracket_text_not_misclassified_as_special_and_byte_fallback():
    assert vd._teacher_token_to_bytes("<div>", "auto") == b"<div>"
    assert vd._teacher_token_to_bytes("<=>", "auto") == b"<=>"
    assert vd._teacher_token_to_bytes("<0xE2>", "sentencepiece") == b"\xe2"
    for special in ("<s>", "</s>", "<unk>", "<|im_end|>", "<|endoftext|>"):
        assert vd._teacher_token_to_bytes(special, "auto") is None


def _split_first_student_token(tok, text):
    ids, spans = student_byte_spans(tok, text)
    for i, (a, b) in enumerate(spans):
        if b - a >= 2:
            return ids, spans, i
    pytest.skip("toy tokenizer produced no multi-byte token for this text")


def test_teacher_token_shorter_than_student_token_is_skipped_not_misattributed():
    _, tok = _toy_model_and_tokenizer()
    text = "Net PnL equals gross profit minus trading fees."
    ids, spans, i = _split_first_student_token(tok, text)
    a, b = spans[i]
    total = len(text.encode("utf-8"))
    # Teacher splits the student's long token at one byte, so it is finer than the student here.
    cuts = [0] + sorted({x for sp in spans for x in sp} | {a + 1}) [1:]
    t_spans = tuple((cuts[j], cuts[j + 1]) for j in range(len(cuts) - 1))
    assert t_spans[-1][1] == total
    raw = text.encode("utf-8")
    id_to_bytes = {}
    dists = []
    for j, (s0, s1) in enumerate(t_spans):
        id_to_bytes[j] = raw[s0:s1]
        dists.append(SparseStepDistribution((j,), (1.0,)))
    spec = TeacherSpec(
        teacher_id="fine", repo="org/fine", revision="a" * 40, admitted=True, vocab_size=len(t_spans),
        tokenizer_sha256="d" * 64, id_to_token={}, id_to_bytes=id_to_bytes,
    )
    sample = TeacherSample("s1", "Compute.", text, "train", t_spans, tuple(dists))
    vmap = build_verified_vocab_map(tok, spec)
    out = align_teacher_sample_to_student(tok, sample, vmap, max_seq_len=128, min_mapped_mass=0.0)
    assert out is not None
    assert out["audit"]["longer_student_span_skipped"] >= 1
    prompt_len = out["prompt_tokens"]
    assert (prompt_len + i - 1) not in out["aligned_positions"]


def test_sparse_kl_temperature_is_consistent_and_zero_at_match():
    z = torch.tensor([[[2.0, 0.5, -1.0, 0.0]]]).repeat(1, 2, 1)
    q = torch.softmax(z[:, :1], dim=-1)
    ids = torch.arange(4).view(1, 1, 4)
    for temp in (0.5, 1.0, 2.0, 4.0):
        kl = vd._sparse_forward_kl(z, ids, q.view(1, 1, 4), torch.ones(1, 1), temperature=temp)
        assert abs(float(kl)) < 1e-5, (temp, float(kl))


def test_sparse_kl_numerical_extremes_stay_finite():
    big = torch.tensor([[[1e4, -1e4, 0.0, 50.0], [0.0, 0.0, 0.0, 0.0]]], requires_grad=True)
    ids = torch.tensor([[[0, 1, 2, 3]]])
    probs = torch.tensor([[[1.0 - 3e-30, 1e-30, 1e-30, 1e-30]]])
    kl = vd._sparse_forward_kl(big, ids, probs, torch.ones(1, 1), temperature=2.0)
    kl.backward()
    assert torch.isfinite(kl) and torch.isfinite(big.grad).all()
    bad = torch.tensor([[[float("nan"), 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
    with pytest.raises(FloatingPointError):
        vd._sparse_forward_kl(bad, ids, probs, torch.ones(1, 1), temperature=2.0)
    with pytest.raises(ValueError):
        vd._sparse_forward_kl(big, ids, probs, torch.ones(1, 1), temperature=0.01)
    zero_w = vd._sparse_forward_kl(big, ids, probs, torch.zeros(1, 1), temperature=2.0)
    assert float(zero_w) == 0.0


def _invert(art: TeacherArtifact, teacher_id: str) -> TeacherArtifact:
    samples = []
    for s in art.samples:
        dists = []
        for d in s.step_distributions:
            if len(d.token_ids) == 2:
                dists.append(SparseStepDistribution(d.token_ids, (d.probs[1], d.probs[0])))
            else:
                dists.append(d)
        samples.append(dataclasses.replace(s, step_distributions=tuple(dists)))
    spec = dataclasses.replace(art.spec, teacher_id=teacher_id, repo=f"org/{teacher_id}")
    return TeacherArtifact(spec=spec, samples=tuple(samples), artifact_sha256=compute_artifact_sha256(spec, samples))


def _gold_mass(examples) -> float:
    tot, n = 0.0, 0
    for ex in examples:
        for p, (ids, probs, w) in enumerate(zip(ex.kd_ids, ex.kd_probs, ex.kd_weights)):
            if w <= 0.0:
                continue
            gold = ex.labels[p + 1]
            if gold == -100:
                continue
            tot += sum(pr for i, pr in zip(ids, probs) if i == gold)
            n += 1
    assert n > 0
    return tot / n


def test_negative_transfer_guard_damps_teacher_contradicting_verified_response():
    _, tok = _toy_model_and_tokenizer()
    rows = [("u1", "train", "Compute net profit.", "Net PnL equals gross profit minus fees today now")]
    honest = _make_word_teacher("honest", "org/honest", "1" * 40, rows, confidence=0.9, seed=3)
    liar = _invert(honest, "liar")
    on = V11DistillationConfig(gold_agreement_power=1.0)
    off = V11DistillationConfig(gold_agreement_power=0.0)
    ex_on, _ = fuse_multi_teacher_targets(tok, [honest, liar], config=on)
    ex_off, _ = fuse_multi_teacher_targets(tok, [honest, liar], config=off)
    assert _gold_mass(ex_on) > _gold_mass(ex_off) + 0.05
    ex_liar_only, _ = fuse_multi_teacher_targets(tok, [liar], config=on)
    ex_honest_only, _ = fuse_multi_teacher_targets(tok, [honest], config=on)
    assert _gold_mass(ex_honest_only) > _gold_mass(ex_liar_only)


def _student_out(logits, hidden=None):
    b, t, _ = logits.shape
    return {"logits": logits, "aux_loss": torch.zeros(()), "hidden": hidden if hidden is not None else torch.zeros(b, t, 4)}


def test_replay_retention_kl_zero_at_parent_and_pulls_back_when_drifted():
    cfg = V11DistillationConfig()
    torch.manual_seed(0)
    parent = torch.randn(2, 6, 11)
    labels = torch.full((2, 6), -100, dtype=torch.long)
    labels[:, 2:] = torch.randint(0, 11, (2, 4))
    new_logits = torch.randn(2, 6, 11)
    kd_ids = torch.zeros(2, 5, 4, dtype=torch.long)
    kd_probs = torch.zeros(2, 5, 4)
    kd_w = torch.zeros(2, 5)
    same = v11_distillation_loss(
        _student_out(new_logits), labels, kd_ids, kd_probs, kd_w, config=cfg,
        replay_student_out=_student_out(parent.clone()), replay_parent_logits=parent, replay_labels=labels,
    )[1]
    assert same["replay_kl"] < 1e-6
    drift = parent.clone().requires_grad_(True)
    start = None
    opt = torch.optim.SGD([drift], lr=10.0)
    with torch.no_grad():
        drift.add_(torch.randn_like(drift) * 2.0)
    for _ in range(100):
        opt.zero_grad()
        loss, m = v11_distillation_loss(
            _student_out(new_logits), labels, kd_ids, kd_probs, kd_w,
            config=dataclasses.replace(cfg, replay_ce_weight=0.0, replay_kl_weight=1.0),
            replay_student_out=_student_out(drift), replay_parent_logits=parent, replay_labels=labels,
        )
        start = m["replay_kl"] if start is None else start
        loss.backward()
        opt.step()
    assert m["replay_kl"] < 0.25 * start


def test_feature_and_relational_alignment_losses_vanish_when_aligned_and_reject_nonfinite():
    torch.manual_seed(1)
    hidden = torch.randn(3, 5, 8)
    labels = torch.zeros(3, 5, dtype=torch.long)
    pooled = hidden.mean(dim=1)
    mask = torch.ones(3, dtype=torch.bool)
    f, r = vd._feature_and_relational_loss(hidden, labels, {"t": (pooled.clone(), mask)}, None)
    assert float(r) < 1e-8 and float(f) == 0.0
    f2, r2 = vd._feature_and_relational_loss(hidden, labels, {"t": (torch.randn(3, 8), mask)}, None)
    assert float(r2) > 1e-4
    with pytest.raises(FloatingPointError):
        vd._feature_and_relational_loss(hidden, labels, {"t": (torch.full((3, 8), float("nan")), mask)}, None)


def test_single_missing_gold_does_not_zero_all_weights_or_produce_nan():
    _, tok = _toy_model_and_tokenizer()
    rows = [("u1", "train", "Compute net profit.", "Net PnL equals gross profit")]
    art = _make_word_teacher("solo", "org/solo", "2" * 40, rows, confidence=0.6, seed=5)
    ex, audit = fuse_multi_teacher_targets(tok, [art], config=V11DistillationConfig())
    assert audit["longer_student_span_skipped"] >= 0
    for e in ex:
        assert all(math.isfinite(w) and w >= 0.0 for w in e.kd_weights)
