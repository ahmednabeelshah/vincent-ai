"""Tests for vincent.learning_core: verified tasks, encodings, architecture neutrality and the cycle rules.

These run on CPU in a few seconds and need no private weights or corpus.
"""
import json
import random
import tempfile
from pathlib import Path

import pytest

from vincent.learning_core import tasks as T
from vincent.learning_core.cycle import (CheckpointGuard, Ledger, Cycle, config_hash, decide, diagnose_result,
                                         sha256_file)


def test_generated_tasks_pass_independent_audit():
    data = T.generate(200, split="train", seed=1, strict=False)
    assert len(data) >= 150
    T.audit_dataset(data)


def test_splits_are_disjoint_by_semantic_identity():
    tr = T.generate(300, split="train", seed=2, strict=False)
    te = T.generate(150, split="test", seed=3, strict=False)
    assert not ({t.sid for t in tr} & {t.sid for t in te})
    assert all(t.split == "train" for t in tr) and all(t.split == "test" for t in te)


@pytest.mark.parametrize("mode", ["direct", "reversed", "scratch"])
def test_render_verify_roundtrip_and_rejects_wrong(mode):
    for t in T.generate(60, split="dev", seed=4, strict=False):
        assert T.verify(t, T.render_response(t, mode), mode)
    t = T.generate(5, split="dev", seed=5, strict=False)[0]
    wrong = T.render_response(t, mode).replace(str(t.answer), str(int(t.answer) + 1)) if mode == "direct" else "ANSWER: -999999"
    assert not T.verify(t, wrong, mode)


def test_scratchpad_steps_are_arithmetically_valid():
    adds = [t for t in T.generate(300, split="train", families=["add", "sub", "mul"], seed=6, strict=False)]
    assert adds
    T.audit_dataset(adds)


def test_digit_encoding_is_atomic_and_prompt_boundary_exact():
    pytest.importorskip("vincent.neural_fusion.vincent_native.tokenizer")   # native source lives on the research lab line
    from vincent.learning_core.encoding import Encoder, digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    tok = get_tokenizer()
    enc = Encoder(tok, "digit", "scratch", max_len=112)
    ids = set(digit_token_ids(tok).values()) if isinstance(digit_token_ids(tok), dict) else set(digit_token_ids(tok))
    t = T.generate(5, split="train", families=["add"], levels=[4], seed=7, strict=False)[0]
    ex = enc.example(t, T.render_response(t, "scratch"))
    n_prompt = ex["prompt_tokens"]
    assert all(v == -100 for v in ex["labels"][:n_prompt])
    assert ex["labels"][n_prompt:] == ex["input_ids"][n_prompt:]
    assert sum(1 for i in ex["input_ids"] if i in ids) >= 8  # operands and answer digits are single tokens


def test_place_value_embedding_is_zero_init_neutral():
    pytest.importorskip("vincent.neural_fusion.vincent_native.architecture")
    import torch
    from vincent.learning_core.arch import build_testbed
    from vincent.learning_core.encoding import digit_token_ids
    from vincent.learning_core.run_arm import get_tokenizer
    tok = get_tokenizer()
    d = digit_token_ids(tok)
    base = build_testbed(tok, d, seed=0, place_value=False, loops=1)
    pv = build_testbed(tok, d, seed=0, place_value=True, loops=1)
    x = torch.randint(0, 700, (2, 16))
    with torch.no_grad():
        a = base(x)["logits"]
        b = pv(x)["logits"]
    assert torch.equal(a, b)


def _res(test, ret=None):
    r = {"test": {"em": test, "by_family": {"add": test}, "by_level": {"1": test}}, "dev_tf": {"response_token_acc": 0.9}}
    if ret is not None:
        r["ret"] = ret
    return r


def test_decide_requires_every_seed_to_improve():
    base = [_res(0.20), _res(0.20)]
    assert decide(base, [_res(0.30), _res(0.31)])["decision"] == "accepted"
    assert decide(base, [_res(0.40), _res(0.19)])["decision"] == "rejected"  # mean up but a seed regressed
    assert decide(base, [_res(0.205), _res(0.206)])["decision"] == "rejected"  # below minimum gain


def test_decide_blocks_retention_regression():
    base = [dict(_res(0.2), ret=0.5), dict(_res(0.2), ret=0.5)]
    cand = [dict(_res(0.3), ret=0.3), dict(_res(0.3), ret=0.3)]
    v = decide(base, cand, retention_key="ret", retention_tol=0.02)
    assert v["decision"] == "rejected" and any("retention" in r for r in v["reasons"])


def test_guard_refuses_to_overwrite_or_tolerate_changed_original():
    with tempfile.TemporaryDirectory() as d:
        orig = Path(d) / "model.bin"
        orig.write_bytes(b"original")
        g = CheckpointGuard(Path(d) / "manifest.json")
        g.register_original(orig)
        with pytest.raises(RuntimeError):
            g.safe_write_path(orig)
        g.verify_originals()
        orig.write_bytes(b"tampered")
        with pytest.raises(RuntimeError):
            g.verify_originals()
        assert sha256_file(orig) != g.manifest[str(orig.resolve())]


def test_cycle_promotes_only_demonstrated_gain_and_remembers_rejections():
    with tempfile.TemporaryDirectory() as d:
        dp = Path(d)
        orig = dp / "orig.bin"
        orig.write_bytes(b"x")
        g = CheckpointGuard(dp / "m.json")
        g.register_original(orig)
        led = Ledger(dp / "ledger.jsonl")

        def runner(cfgs):  # deterministic stand-in: "good" helps, "bad" hurts one seed
            out = []
            for c in cfgs:
                gain = 0.1 if c.get("good") else (0.2 if c["seed"] == 0 and c.get("bad") else (-0.05 if c.get("bad") else 0.0))
                out.append(_res(0.2 + gain))
            return out

        cyc = Cycle(dp / "work", g, led, runner, {"good": False, "bad": False})
        base = runner([dict(cyc.base_cfg, seed=s) for s in (0, 1)])
        hyps = [{"name": "bad", "mutation": {"bad": True}}, {"name": "good", "mutation": {"good": True}}]
        log = cyc.run(hyps, base)
        assert [e["decision"] for e in log] == ["rejected", "accepted"]
        assert cyc.base_cfg["good"] is True and cyc.base_cfg["bad"] is False
        assert (dp / "work" / "candidates" / "good.json").exists()
        # the accepted hypothesis is already in the base and is not proposed again
        assert [h["name"] for h in cyc.propose(hyps)] == ["bad"]  # new incumbent, so a fresh config
        # a rejection is keyed on the full config: an unchanged incumbent never re-runs the same rejected test
        cyc2 = Cycle(dp / "work2", g, led, runner, {"good": False, "bad": False})
        assert [h["name"] for h in cyc2.propose(hyps)] == ["good"]
        assert orig.read_bytes() == b"x"


def test_diagnose_flags_weak_families_and_gap():
    r = _res(0.2)
    r["test"]["by_family"] = {"add": 0.9, "mul": 0.05}
    r["dev_tf"]["response_token_acc"] = 0.95
    rep = diagnose_result(r)
    assert rep["weak_families"] == ["mul"] and rep["exactness_gap"] > 0.4


def test_config_hash_ignores_name_and_seed_only():
    assert config_hash({"a": 1, "seed": 0, "name": "x"}) == config_hash({"a": 1, "seed": 5, "name": "y"})
    assert config_hash({"a": 1}) != config_hash({"a": 2})


def test_extended_scratchpad_steps_are_verified_for_trading_and_division_families():
    fams = ["mul", "pnl", "funding", "margin", "position", "drawdown", "mod", "digit_sum", "seq_next"]
    data = T.generate(400, split="train", families=fams, seed=11, strict=False)
    rep = T.audit_dataset(data)
    assert rep["scratch_steps_checked"] > 400
    for t in data:
        assert t.steps2 and T.verify(t, T.render_response(t, "scratch2"), "scratch2")


def test_audit_catches_a_corrupted_division_step():
    t = T.generate(50, split="train", families=["margin"], levels=[3], seed=12, strict=False)[0]
    bad = T.Task(t.family, t.operands, t.level, t.template, t.prompt, t.answer, t.steps, ("9=9r9",) + t.steps2[1:])
    with pytest.raises(ValueError):
        T.audit_dataset([bad])
