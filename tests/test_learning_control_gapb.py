"""Gap study round B: bank modes, token weighting arms and their shuffled nulls, rehearsal null, format versus reasoning metrics, protocol consistency. CPU only."""
import json
import random
from pathlib import Path

import pytest
import torch

from vincent.learning_control import control as C
from vincent.learning_control import gap as G
from vincent.learning_control import gapb as B
from vincent.learning_control import gapb_aggregate as GA
from vincent.learning_control import mechanisms as M
from vincent.learning_control import traces
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def env():
    torch.set_num_threads(1)
    tok = get_tokenizer()
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    data = G.build_data(5, 200)
    return {"tok": tok, "enc": enc, "data": data, "cm": G.ClassMap(enc), "digits": digit_token_ids(tok)}


def _base(env, seed=5):
    return build_testbed(env["tok"], env["digits"], seed=seed, max_seq_len=256).base


def _x(env, n=4):
    cm = env["cm"]
    rows = [cm.get(t, i % 4) for i, t in enumerate(env["data"]["train"][:n])]
    rows = [r for r in rows if r is not None]
    return G._pad(rows, env["enc"], "input_ids", env["enc"].pad), rows


def test_protocol_arm_tables_are_consistent_and_exclude_failed_experiments():
    assert "choice_aux" not in B.ARMS
    for proto, arms in B.PROTOCOL_ARMS.items():
        assert set(arms) <= set(B.ARMS) and len(set(arms)) == len(arms)
    for arm, null in B.NULL_OF.items():
        assert arm in B.ARMS and null in B.ARMS
    # no arm of gapA is repeated with the same setting: W is not in round B, W5 has a different weight; R is replaced by the continual protocol
    assert "W" not in B.ARMS and "R" not in B.ARMS and B.WEIGHT_ARMS["W5"] == {0: 0.5}
    total = sum(len(a) * (3 if p == "long" else 5) for p, a in B.PROTOCOL_ARMS.items())
    assert total <= 128


def test_bank_mode_normal_is_bitwise_control_lm(env):
    x, _ = _x(env)
    base = _base(env)
    a = M.ControlLM(base, ())(x)["logits"]
    b = B.BankLM(base, "normal")(x)["logits"]
    assert torch.equal(a, b)


def test_bank_modes_remove_or_scramble_bank_computation(env):
    x, _ = _x(env, 4)
    base = _base(env)
    normal = B.BankLM(base, "normal")(x)["logits"]
    none = B.BankLM(base, "none")(x)["logits"]
    perm = B.BankLM(base, "perm")(x)["logits"]
    assert not torch.allclose(normal, none) and not torch.allclose(normal, perm) and not torch.allclose(none, perm)
    # none equals a model whose peers return zeros
    patched = _base(env)
    for _, peer in patched.iter_peers():
        peer.forward = lambda h, _p=peer: torch.zeros_like(h)
    assert torch.allclose(B.BankLM(patched, "normal")(x)["logits"], none, atol=1e-6)
    # perm: peer output of the neighbouring row; a single row batch gets no bank output at all
    one = x[:1]
    assert torch.allclose(B.BankLM(base, "perm")(one)["logits"], B.BankLM(base, "none")(one)["logits"], atol=1e-6)
    # causality: changing a later token of row 0 does not change earlier logits of any row in perm mode
    x2 = x.clone()
    x2[0, -1] = (x2[0, -1] + 1) % env["tok"].vocab_size
    l1, l2 = B.BankLM(base, "perm")(x)["logits"], B.BankLM(base, "perm")(x2)["logits"]
    assert torch.allclose(l1[:, :-1], l2[:, :-1], atol=1e-5)


def test_bank_arms_share_parameter_counts_and_refilled_banks_differ(env):
    a, b = _base(env), _base(env)
    B.refill_banks(b, 5)
    pa = sum(p.numel() for p in a.parameters())
    assert pa == sum(p.numel() for p in b.parameters())
    ba = [x for x in a.buffers() if x.dtype == torch.int8]
    bb = [x for x in b.buffers() if x.dtype == torch.int8]
    assert [t.shape for t in ba] == [t.shape for t in bb] and any(not torch.equal(p, q) for p, q in zip(ba, bb))
    # the other parameters (embedding, attention, head) are untouched by the refill
    assert torch.equal(a.embed.weight, b.embed.weight)


def test_weight_arms_and_their_nulls(env):
    d, enc, cm = env["data"], env["enc"], env["cm"]
    model = B.BankLM(_base(env), "normal")
    rows = [cm.get(t, 0) for t in d["train"][:6]]
    rows = [r for r in rows if r is not None]
    x = G._pad(rows, enc, "input_ids", enc.pad)
    for arm, null in B.NULL_OF.items():
        if arm not in B.WEIGHT_ARMS:
            continue
        w = B.WeightTrainer(model, enc, cm, arm, lr=1e-3, bs=4, seed=1)._weights(rows, x)
        ws = B.WeightTrainer(model, enc, cm, null, lr=1e-3, bs=4, seed=1)._weights(rows, x)
        moved = 0
        for i, r in enumerate(rows):
            pos = [p for p, c in enumerate(r["cls"]) if c >= 0]
            a, b = sorted(round(float(w[i, p]), 5) for p in pos), sorted(round(float(ws[i, p]), 5) for p in pos)
            assert a == b
            assert all(float(w[i, p]) == pytest.approx(B.WEIGHT_ARMS[arm].get(r["cls"][p], 1.0), abs=1e-6) for p in pos)
            moved += int(any(float(w[i, p]) != float(ws[i, p]) for p in pos))
        assert moved >= len(rows) - 2, arm


def test_every_new_arm_trains_a_step(env):
    d, enc, cm = env["data"], env["enc"], env["cm"]
    tasks = d["train"][:4]
    for arm in ("W5", "W5shuf", "C", "Cshuf", "D", "Dshuf", "A", "Ashuf", "nobank", "bankperm", "K", "Kshuf"):
        base = _base(env)
        model = B.BankLM(base, B.BANK_ARMS.get(arm, "normal"))
        tr = B.make_trainer(arm, model, enc, cm, lr=1e-3, bs=4, seed=5, extra_pool=d["pool"], enc_letter=enc)
        loss = tr.step(tasks, 10)
        assert loss == loss and loss > 0, arm
    assert model.bank_mode == "normal"


def test_rehearsal_null_keeps_programs_but_swaps_responses(env):
    d, enc, cm = env["data"], env["enc"], env["cm"]
    pool = traces.generate(60, 3, families=B.FAMILY_A)
    assert {t["family"] for t in pool} <= set(B.FAMILY_A) and set(B.FAMILY_A).isdisjoint(B.FAMILY_B)
    model = B.BankLM(_base(env), "normal")
    real = B.RehearseTrainer(model, enc, cm, pool, 4, False, lr=1e-3, bs=4, seed=1)
    null = B.RehearseTrainer(model, enc, cm, pool, 4, True, lr=1e-3, bs=4, seed=1)
    er, en = real._extra(), null._extra()
    assert all(t["trace"] == next(p for p in pool if p["source"] == t["source"])["trace"] for t, _ in er)
    assert any(t["trace"] != next(p for p in pool if p["source"] == t["source"])["trace"] for t, _ in en)
    assert [t["source"] for t, _ in er] == [t["source"] for t, _ in en]            # same programs and rotations, only the responses differ
    loss = real.step(d["train"][:4], 10)
    assert loss > 0 and real.extra_tokens > 0


def test_reasoning_metrics_separate_format_from_content(env):
    model = B.BankLM(_base(env), "normal")
    wide = env["data"]["wide"][:6]
    rm = B.reasoning_metrics(model, env["cm"], wide)
    tf = G.tf_class_metrics(model, env["cm"], wide)
    assert rm["rows"] == tf["rows"] and rm["numbers_copy"] > 0 and rm["numbers_derived"] > 0
    assert 0.0 <= rm["full_exact"] <= min(rm["format_exact"], rm["content_exact"]) + 1e-9
    assert rm["full_exact"] == pytest.approx(tf["exact_tf"], abs=1e-4)           # full exact is exactly teacher forced exactness
    # an untrained model gets no whole number right; whole number accuracy never exceeds digit accuracy
    assert rm["copy_number_acc"] <= tf["acc_by_class"]["number_copy"] + 1e-9 and rm["derived_number_acc"] <= tf["acc_by_class"]["number_derived"] + 1e-9


def test_aggregator_rules_on_synthetic_records():
    def rec(arm, seed, proto="native160", **k):
        base = {"content_acc": 0.3, "token_acc": 0.7, "letter_acc_given_gold": 0.25, "template": 0.9, "copy": 0.3, "derived": 0.3, "cx": 0.0, "fx": 0.5, "fe": 0.0, "ce": 3.0}
        base.update(k)
        return {"arm": arm, "seed": seed, "protocol": proto, "history": [],
                "final": {"tf": {"content_acc": base["content_acc"], "token_acc": base["token_acc"], "letter_acc_given_gold": base["letter_acc_given_gold"],
                                 "acc_by_class": {"template": base["template"]}}, "retention": {"response_ce": base["ce"]},
                          "reasoning": {"copy_number_acc": base["copy"], "derived_number_acc": base["derived"], "content_exact": base["cx"], "format_exact": base["fx"], "full_exact": base["fe"]}}}
    rs = [rec("control", s) for s in range(5)] + [rec("W5", s, content_acc=0.36) for s in range(5)] + [rec("W5shuf", s) for s in range(5)]
    rs += [rec("C", s, copy=0.40, template=0.80) for s in range(5)] + [rec("Cshuf", s) for s in range(5)]
    arms = GA.by_arm(rs, "native160")
    assert GA.verdict(arms, "W5", 5)["status"] == "SUPPORTED"
    v = GA.verdict(arms, "C", 5)            # copy gain but the template guard fails: format bought the number accuracy
    assert v["status"] == "NOT_SUPPORTED" and v["guards"]["template_not_worse"] is False and v["checks"]["mean_gain"]
    with pytest.raises(ValueError):
        GA.by_arm(rs + [rec("control", 0)], "native160")


def test_manifest_matches_protocol_tables():
    path = ROOT / "experiments" / "learning_control" / "GAPB_RUN.json"
    if not path.exists():
        pytest.skip("manifest not yet committed")
    m = json.loads(path.read_text())
    assert m["compute"] == "github-actions-cpu" and m["name"] == "gapB"
    for cell in m["cells"]:
        assert set(cell["arms"]) <= set(B.PROTOCOL_ARMS[cell["protocol"]])
