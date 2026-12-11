from tests.gptoss_stack import require_gptoss_stack

require_gptoss_stack()

import random

import pytest
import torch

from vincent.distill_xarch import toy
from vincent.distill_xarch.align import AlignmentError, align_spans
from vincent.distill_xarch.data import collate
from vincent.distill_xarch.experiment import cached_pipeline
from vincent.distill_xarch.kd import (TokenizerMismatchError, require_token_kd, span_binary_kl, token_kd_loss,
                                      tokenizers_compatible, uld_topk_distance)
from vincent.distill_xarch.train import (ProgressiveSchedule, RepresentationAligner, Stage, evaluate, train_student)


@pytest.fixture(scope="module")
def pipe():
    return cached_pipeline(0)


def test_tokenizers_really_differ(pipe):
    world, prep, ex = pipe
    tt, st = world.teacher_tok, world.student_tok
    assert len(tt) != len(st) and not tokenizers_compatible(tt, st)
    assert tt("12+34=46", add_special_tokens=False).input_ids != st("12+34=46", add_special_tokens=False).input_ids
    # aligned spans exist and are strictly coarser than at least one side somewhere
    spans = [s for e in ex["teacher_train"] for s in e.spans]
    assert spans and any((s.t[1] - s.t[0]) != (s.s[1] - s.s[0]) for s in spans)


def test_tokenizer_mismatch_prevents_token_kd(pipe):
    world, _, _ = pipe
    with pytest.raises(TokenizerMismatchError):
        require_token_kd(world.teacher_tok, world.student_tok)
    with pytest.raises(TokenizerMismatchError):
        token_kd_loss(torch.zeros(2, 5, 300), torch.zeros(2, 5, len(world.teacher_tok)), torch.ones(2, 5))
    require_token_kd(world.teacher_tok, world.teacher_tok)


def test_same_vocab_token_kd_reduces_kl(pipe):
    """Token-level logit KD when the tokenizer matches: a mixture-of-experts student on the teacher's tokenizer."""
    world, prep, _ = pipe
    tok = world.teacher_tok
    teacher = world.teachers["teacher-alpha"].model
    student = toy.make_student(tok, seed=0)
    texts = [r.prompt_text + r.response for r in prep["records"] if r.provenance.teacher_id == "teacher-alpha"][:64]
    enc = tok(texts, add_special_tokens=False, padding=True, return_tensors="pt")
    ids, mask = enc.input_ids, enc.attention_mask
    with torch.no_grad():
        tl = teacher(input_ids=ids, attention_mask=mask).logits
    kl = lambda: float(token_kd_loss(student(input_ids=ids, attention_mask=mask).logits, tl, mask, temperature=2.0))
    with torch.no_grad():
        before = kl()
    opt = torch.optim.AdamW(student.parameters(), lr=3e-3)
    for step in range(25):
        b = torch.tensor(random.Random(step).sample(range(len(texts)), 16))
        loss = token_kd_loss(student(input_ids=ids[b], attention_mask=mask[b]).logits, tl[b], mask[b], temperature=2.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = kl()
    assert after < 0.5 * before


def test_byte_offset_alignment_units():
    text = "ab é12"                                                   # é is two UTF-8 bytes
    t_off = [(0, 2), (2, 4), (4, 6)]                                  # "ab", " é", "12"
    s_off = [(0, 1), (1, 2), (2, 3), (3, 4), (3, 4), (4, 5), (5, 6)]  # chars; é split into two byte pieces
    sp = align_spans(text, t_off, s_off)
    assert [(s.start, s.end) for s in sp] == [(0, 2), (2, 5), (5, 7)]
    assert [s.t for s in sp] == [(0, 1), (1, 2), (2, 3)] and [s.s for s in sp] == [(0, 2), (2, 5), (5, 7)]
    with pytest.raises(AlignmentError):
        align_spans(text, [(0, 2), (4, 6), (2, 4)], s_off)            # non-monotonic offsets


def test_span_binary_kl_properties():
    t = torch.log(torch.tensor([0.9, 0.5, 0.01]))
    assert torch.allclose(span_binary_kl(t, t), torch.zeros(3), atol=1e-6)
    assert (span_binary_kl(t, torch.log(torch.tensor([0.5, 0.9, 0.2]))) > 0).all()
    s = torch.log(torch.tensor([0.3, 0.3, 0.3])).requires_grad_()
    span_binary_kl(t, s).sum().backward()
    assert s.grad[0] < 0 and s.grad[2] > 0                            # pushes q up toward 0.9, down toward 0.01
    pt = torch.log_softmax(torch.tensor([[3.0, 1.0, 0.0, -1.0]]), -1)
    assert float(uld_topk_distance(pt[:, :3], torch.tensor([[-1.0, 3.0, 0.0, 1.0]]))) < 1e-6   # permutation-invariant


def _only(name, steps):
    return ProgressiveSchedule([Stage(name, 0.0, {name: 1.0})], steps)


@pytest.mark.parametrize("loss,metric", [("kd_span", "span_kl"), ("kd_uld", "uld")])
def test_cross_vocab_kd_reduces_heldout_divergence(pipe, loss, metric):
    world, prep, ex = pipe
    pad = world.student_tok.pad_token_id
    student = toy.make_student(world.student_tok, seed=3)
    before = evaluate(student, pad, [], ex["teacher_test"])[metric]
    train_student(student, pad, [], ex["teacher_train"], _only(loss, 40), 40, seed=3)
    after = evaluate(student, pad, [], ex["teacher_test"])[metric]
    assert after < 0.5 * before, (before, after)


def test_representation_alignment_improves_cosine(pipe):
    world, prep, ex = pipe
    pad = world.student_tok.pad_token_id
    student = toy.make_student(world.student_tok, seed=4)
    for p in student.parameters():
        p.requires_grad_(False)                                       # train only the projection
    dims = {t: world.teachers[t].model.config.hidden_size for t in world.teachers}
    torch.manual_seed(0)
    al = RepresentationAligner(student.config.hidden_size, dims)
    assert student.config.hidden_size != dims["teacher-alpha"]
    before = evaluate(student, pad, [], ex["teacher_test"], aligner=al)["repr_cosine"]
    train_student(student, pad, [], ex["teacher_train"], _only("repr", 40), 40, seed=4, aligner=al)
    after = evaluate(student, pad, [], ex["teacher_test"], aligner=al)["repr_cosine"]
    assert after > before + 0.3, (before, after)
