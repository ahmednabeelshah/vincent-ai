"""Tests for the stage 2 additions of vincent.learning_control: independent evaluation, expanded native model, cached head scope,
head scope study rules and result slimming. CPU only, no private weights."""
import random

import pytest
import torch

from experiments.native_diagnostic_v2 import tasks as V2
from vincent.learning_control import control as C
from vincent.learning_control import mechanisms as M
from vincent.learning_control import traces as T
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

torch.set_num_threads(1)


@pytest.fixture(scope="module")
def tok():
    return get_tokenizer()


@pytest.fixture(scope="module")
def ev():
    return V2.generate_tasks(64)


@pytest.fixture(scope="module")
def train(ev):
    return T.generate(240, 3, exclude_sources=T.sources(ev))


def fresh_base(tok, seed=0):
    return build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=256).base


def _fake(arm, seed, accs, ce):
    return {"arm": arm, "seed": seed, "enc": "digit", "resp": "trace", "steps": 10, "bs": 4,
            "final": {"v2_generation": {"task_accuracy": sum(accs) / len(accs), "per_task": accs, "valid_format_rate": 1.0},
                      "wide_teacher_forced": {"response_ce": ce}, "v2_forced_choice": None}}


# ------------------------------------------------------------------------------------ independent evaluation
def _fake2(arm, seed, accs, ce, secs=100.0):
    d = _fake(arm, seed, accs, ce)
    d["seconds"] = secs
    d["trainable"] = {"trainable_fp32": 10}
    return d


def test_independent_eval_agrees_with_aggregate_on_clear_cases():
    from vincent.learning_control import independent_eval as I
    n = 64
    base = [0.25] * n
    res = [_fake2("control", s, base, 1.0) for s in (0, 1, 2)]
    res += [_fake2("good", s, [0.5] * n, 0.9) for s in (0, 1, 2)]
    res += [_fake2("flat", s, base, 1.0) for s in (0, 1, 2)]
    res += [_fake2("badce", s, [0.5] * n, 1.3) for s in (0, 1, 2)]
    res += [_fake2("slow", s, [0.5] * n, 0.9, 200.0) for s in (0, 1, 2)]
    out = I.evaluate(res)[0]["arms"]
    assert out["good"]["verdict"] == "SELECTED" and not out["good"]["cpu_flag"]
    assert out["flat"]["verdict"] == "REJECTED" and out["badce"]["verdict"] == "REJECTED"
    assert out["slow"]["verdict"] == "SELECTED" and out["slow"]["cpu_flag"]
    assert I.holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert "SELECTED" in I.render(I.evaluate(res))


def test_mechanisms_are_noops_on_the_expanded_native_model():
    """The real native model has 56 expansion blocks per bank; wrap one built at reduced scale and check the bitwise no-op there too."""
    from experiments.v9b_r3.cpu_inference_bench import build_bench_model
    model, _ = build_bench_model(scale=0.05, max_seq_len=64)
    x = torch.randint(0, 700, (2, 20))
    with torch.no_grad():
        ref = model(x)["logits"]
        for combo in [(m,) for m in M.MECHANISMS] + [tuple(M.MECHANISMS)]:
            assert torch.equal(M.ControlLM(model, combo).eval()(x)["logits"], ref), combo
        repo = model.layers[0].peer_ids[0]
        assert not torch.equal(M.ControlLM(model, ()).eval()(x, omit_peer=repo)["logits"], ref)


# ------------------------------------------------------------------------------------------- cached head scope
@pytest.mark.parametrize("mechs,kw", [((), {}), (("head_bias",), {}), (("head_bias", "head_tie"), {"choice_aux": 0.5}),
                                       (("head_tie",), {"answer_weight": True}), (("head_bias",), {"pcgrad_groups": 2})])
def test_cached_head_training_equals_full_model_training(tok, train, mechs, kw):
    from vincent.learning_control import cached_head as H
    enc = C.ControlEncoder(tok, "digit", "letter", answer_weight=3.0 if kw.get("answer_weight") else 1.0)
    pool = train[:24]
    full = M.ControlLM(fresh_base(tok, 4), mechs)
    for n, p in full.named_parameters():
        p.requires_grad_(n == "base.lm_head.weight" or n in ("head_bias", "head_tie"))
    tr = C.ControlTrainer(full, enc, bs=6, seed=4, choice_aux=kw.get("choice_aux", 0.0), pcgrad_groups=kw.get("pcgrad_groups", 0))
    # the cached trainer must see the same tasks in the same order, so drive both from one explicit batch list
    ref_body = M.ControlLM(fresh_base(tok, 4), ())
    feats = H.extract(ref_body, enc, pool)
    hm = H.HeadModel(ref_body.base, mechs)
    ct = H.CachedHeadTrainer(hm, feats, pool, enc.letter_ids, bs=6, seed=4, choice_aux=kw.get("choice_aux", 0.0),
                             answer_weight=kw.get("answer_weight", False), pcgrad_groups=kw.get("pcgrad_groups", 0))
    rng = random.Random(77)
    for _ in range(4):
        idx = [rng.randrange(len(pool)) for _ in range(6)]
        a = tr.step([pool[i] for i in idx], 4)
        b = ct.step(idx, 4)
        assert abs(a - b) < 0.05, (a, b)       # the full model adds 0.01 x router aux loss, which has no gradient into the head
    assert torch.allclose(full.base.lm_head.weight, hm.head, atol=1e-5)
    if "head_bias" in mechs:
        assert torch.allclose(full.head_bias, hm.bias, atol=1e-5)
    if "head_tie" in mechs:
        assert torch.allclose(full.head_tie, hm.tie, atol=1e-5)


def test_cached_head_rejects_body_mechanisms(tok):
    from vincent.learning_control import cached_head as H
    with pytest.raises(ValueError):
        H.HeadModel(fresh_base(tok), ("fusion_gate",))


def test_cached_forced_choice_matches_full_model(tok, ev):
    from vincent.learning_control import cached_head as H
    enc = C.ControlEncoder(tok, "digit", "letter")
    m = M.ControlLM(fresh_base(tok), ("head_bias",))
    sub = ev[:6]
    feats = H.extract(m, enc, sub)
    hm = H.HeadModel(m.base, ("head_bias",))
    got = H.forced_choice(hm, feats, sub, enc.letter_ids)
    want = C.forced_choice(m, enc, sub)
    assert got["forced_choice_mean"] == want["forced_choice_mean"]


def test_head_scope_summary_rules():
    from vincent.learning_control import head_scope as S

    def fake(seed, gain_arm, ce_arm=0.0, em_arm=0.0):
        arms = {}
        for n in S.ARMS:
            base = {"v2": {"forced_choice_mean": 0.25, "per_task": [0.25] * 64}, "retention_after": {"em": 0.3, "response_ce": 0.2}}
            if n == "good":
                base = {"v2": {"forced_choice_mean": 0.25 + gain_arm, "per_task": [0.25 + gain_arm] * 64},
                        "retention_after": {"em": 0.3 + em_arm, "response_ce": 0.2 + ce_arm}}
            arms[n] = base
        return {"seed": seed, "arms": arms, "retention_before": {"em": 0.3, "response_ce": 0.2}}

    S.ARMS["good"] = {"mech": []}
    try:
        rows = {r["arm"]: r for r in S.summarize([fake(s, 0.1) for s in range(3)])}
        assert rows["good"]["verdict"] == "ACCEPTED" and rows["head_bias"]["verdict"] == "REJECTED"
        assert S.summarize([fake(s, 0.1, ce_arm=0.2) for s in range(3)])[-1]["verdict"] == "REJECTED"
        assert "good" in S.render(S.summarize([fake(s, 0.1) for s in range(3)]), [fake(s, 0.1) for s in range(3)])
    finally:
        del S.ARMS["good"]


def test_slim_keeps_evaluation_fields_and_finds_missing(tmp_path):
    from vincent.learning_control import slim as S
    from vincent.learning_control import independent_eval as I
    full = {"arm": "control", "seed": 0, "enc": "digit", "resp": "trace", "steps": 10, "bs": 4, "lr": 0.002, "seconds": 5.0, "mechanisms": [],
            "trainable": {"trainable_fp32": 10, "frozen_int8": 3}, "history": [{"train_loss": 0.5}],
            "init": {"grad": {"grad_norm_by_group": {"lm_head": 1.0}, "mean_family_cosine": 0.5}, "peer_ablation": {"mean_omit_delta": 0.0}},
            "final": {"v2_generation": {"task_accuracy": 0.3, "per_task": [0.25] * 4, "ci95": [0.2, 0.4], "valid_format_rate": 1.0,
                                        "letter_pick_counts": {}, "per_family": {}, "evidence_above_chance": False},
                      "dev_generation": {"task_accuracy": 0.3}, "wide_teacher_forced": {"response_ce": 0.1, "response_token_acc": 0.9},
                      "v2_forced_choice": None, "grad": {"grad_norm_by_group": {}, "mean_family_cosine": 0.0, "frac_conflicting_pairs": 0.5},
                      "peer_ablation": {"mean_omit_delta": 0.0}, "head": {}}}
    row = S.slim_one(full)
    assert row["final"]["v2_generation"]["per_task"] == [0.25] * 4 and row["final_train_loss"] == 0.5
    assert I.evaluate([dict(row)])[0]["arms"] == {}          # a lone control yields no arm rows
    manifest = {"seeds": [0, 1], "cells": [{"enc": "digit", "resp": "trace", "arms": ["control", "pcgrad"]}]}
    miss = S.missing([row], manifest)
    assert {"enc": "digit", "resp": "trace", "arm": "pcgrad", "seed": 1} in miss and len(miss) == 3
