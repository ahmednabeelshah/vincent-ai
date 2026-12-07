"""ws_improve: engine + skills correctness (exact split disjointness, verifier agreement, gate logic, reservoir
sampling, EWC, LoRA merge/unwrap, and a tiny end-to-end cycle). CPU, single thread, < ~30 s."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import copy
import random
from collections import Counter

import pytest
import torch
import torch.nn as nn

from vincent.improve import engine as E
from vincent.improve import skills as S
from vincent.training import lora
from vincent.training.tinylm import TinyConfig, TinyLM, collate

torch.set_num_threads(1)


# ------------------------------------------------------------------ skills
def test_splits_are_disjoint_and_prompt_determined():
    seen = {}
    for sk in S.SKILL_NAMES:
        for split in S.SPLITS:
            for p, a in S.make(sk, 150, 7, split):
                assert S.split_of(p) == split
                assert seen.setdefault(p, split) == split           # no prompt ever lands in two splits
    assert len(S.make("add_1d", 500, 1, "gate")) < 500               # tiny input space: shorter, never padded with repeats
    gate = S.make("add_1d", 500, 1, "gate")
    assert len({p for p, _ in gate}) == len(gate)                    # held-out splits are unique by default
    assert S.make("add_2d_carry", 20, 3, "train") == S.make("add_2d_carry", 20, 3, "train")   # deterministic in seed
    with pytest.raises(ValueError):
        S.make("add_1d", 1, 0, "bogus")


def test_skills_partition_and_skill_of_is_inverse():
    for sk in S.SKILL_NAMES:
        for p, a in S.make(sk, 60, 11, "train"):
            assert S.skill_of(p) is not None
            if sk not in ("add_1d", "mul_1d"):                       # 1-digit add/mul share operand sets but differ in op
                assert S.skill_of(p) == sk
            assert S.parse(p)[1] == S.SKILLS[sk].op
            assert S.verify_example(p, a)


def test_verifier_catches_corruption_and_garbage():
    pairs = S.make("sub_2d_borrow", 80, 5, "train")
    kept, rej = S.verify_batch(pairs)
    assert rej == 0 and kept == pairs
    bad = S.corrupt(pairs, seed=1)                                  # every label off by +-1 or +-10
    kept2, rej2 = S.verify_batch(bad)
    assert rej2 == len(bad) and not kept2
    half = S.corrupt(pairs, seed=1, frac=0.5)
    assert 0 < S.verify_batch(half)[1] < len(half)
    assert not S.verify_example("not a prompt=", "3") and not S.verify_example("2**3=", "8") and not S.verify_example("1+2=", "x")


def test_error_types_hand_cases():
    assert S.error_type("58+67=", "125") == "correct"
    assert S.error_type("58+67=", "15") == "dropped_carry"          # per-column (8+7)%10=5, (5+6)%10=1, carries dropped
    assert S.error_type("58+67=", "115") == "off_by_power10"
    assert S.error_type("5-9=", "4") == "sign_error"
    assert S.error_type("5-9=", "-3") == "near_miss"
    assert S.error_type("5+3=", "abc") == "non_numeric"
    assert S.error_type("92-58=", "46") == "borrow_error"    # gold 34; per-column |2-8|=6, |9-5|=4 -> 46
    assert S.error_type("42-18=", "36") == "borrow_error"    # gold 24; per-column |2-8|=6, |4-1|=3 -> 36
    assert S.error_type("92-58=", "4444") == "length_error"
    assert S.error_type("92-58=", "99") == "other"
    assert S.error_type("99+99=", "88") == "dropped_carry"   # per-column (9+9)%10 -> 88 (gold 198)


def test_features_and_error_analysis_shapes():
    f = S.features("58+67=")
    assert f["carries"] == 2 and f["len_a"] == 2 and f["borrow"] is False and f["len_result"] == 3
    assert S.features("42-48=")["negative"] is True
    prompts = [p for p, _ in S.make("add_2d_carry", 20, 2, "train")] + [p for p, _ in S.make("mul_1d", 20, 2, "train")]
    gold = [a for _, a in S.make("add_2d_carry", 20, 2, "train")] + [a for _, a in S.make("mul_1d", 20, 2, "train")]
    ea = S.error_analysis(prompts, gold)
    assert all(v["acc"] == 1.0 for v in ea["skills"].values()) and not ea["error_types"]
    ea2 = S.error_analysis(prompts, ["0"] * len(prompts))
    assert sum(sum(c.values()) for c in ea2["error_types"].values()) > 0


# ------------------------------------------------------------------ replay buffer / EWC / LoRA unwrap
def test_reservoir_sampling_is_uniform():
    counts = Counter()
    trials, n, cap = 400, 50, 10
    for t in range(trials):
        rb = E.ReplayBuffer(cap, seed=t)
        rb.add("s", [(str(i), "") for i in range(n)])
        assert len(rb.items["s"]) == cap
        counts.update(p for p, _ in rb.items["s"])
    expected = trials * cap / n                                   # each item retained with probability cap/n
    assert max(abs(counts[str(i)] - expected) for i in range(n)) < 5 * (expected * (1 - cap / n)) ** 0.5
    rb = E.ReplayBuffer(5)
    rb.add("a", [("1+1=", "2")])
    rb.add("b", [("2+2=", "4")])
    got = Counter(rb.sample(400, random.Random(0)))
    assert abs(got[("1+1=", "2")] - 200) < 50 and E.ReplayBuffer(3).sample(5, random.Random(0)) == []   # skill-balanced; empty ok


def _tiny(seed=0):
    return TinyLM(TinyConfig(d=24, layers=1, heads=2, ff=48, max_len=32), seed=seed)


def test_fisher_normalised_and_ewc_penalty_quadratic():
    m = _tiny()
    data = S.make("add_1d", 40, 0, "train")
    F = E.fisher_diag(m, data, n_batches=4, bs=8)
    flat = torch.cat([f.flatten() for f in F.values()])
    assert float(flat.mean()) == pytest.approx(1.0, rel=1e-4) and bool((flat >= 0).all())
    anchor = {n: p.detach().clone() for n, p in m.named_parameters()}
    assert float(E.ewc_penalty(m, anchor, F)) == 0.0
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1)
    pen1 = float(E.ewc_penalty(m, anchor, F))
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.1)                                            # displacement doubles -> penalty x4
    assert float(E.ewc_penalty(m, anchor, F)) == pytest.approx(4 * pen1, rel=1e-3)


def test_merge_and_unwrap_is_function_preserving_and_restores_architecture():
    m = _tiny()
    ids, _ = collate(S.make("add_1d", 4, 0, "train"))
    ref_arch = {k: v.shape for k, v in m.state_dict().items()}
    lora.apply_lora(m, r=4, alpha=8)
    for mod in m.modules():
        if isinstance(mod, lora.LoRALinear):
            nn.init.normal_(mod.B, std=0.05)
    m.eval()
    with torch.no_grad():
        before = m(ids)
    E.merge_and_unwrap(m)
    with torch.no_grad():
        after = m(ids)
    assert torch.allclose(before, after, atol=1e-4)
    assert {k: v.shape for k, v in m.state_dict().items()} == ref_arch
    assert all(p.requires_grad for p in m.parameters()) and not any(isinstance(x, lora.LoRALinear) for x in m.modules())


# ------------------------------------------------------------------ promotion gate
def _scores(n, rates, seed=0):
    rng = random.Random(seed)
    return {s: [float(rng.random() < r) for _ in range(n)] for s, r in rates.items()}


def test_gate_promotes_clear_gain_rejects_noise_forgetting_and_regression():
    cfg = E.EngineConfig(min_gain=0.05, tol=0.03, boot_iters=1000)
    champ = {"t": [0.0] * 60 + [1.0] * 40, "m": [1.0] * 90 + [0.0] * 10, "o": [1.0] * 50 + [0.0] * 50}
    good = {"t": [1.0] * 60 + [1.0] * 40, "m": list(champ["m"]), "o": list(champ["o"])}
    assert E.gate_decision(champ, good, "t", ["m"], cfg)["passed"]
    noise = {**good, "t": list(champ["t"])}
    r = E.gate_decision(champ, noise, "t", ["m"], cfg)
    assert not r["passed"] and "no significant gain" in r["reasons"][0]
    forget = {**good, "m": [1.0] * 70 + [0.0] * 30}
    r = E.gate_decision(champ, forget, "t", ["m"], cfg)
    assert not r["passed"] and any("forgetting on mastered m" in x for x in r["reasons"])
    regress = {**good, "o": [1.0] * 20 + [0.0] * 80}                # not mastered, but a statistically clear drop
    r = E.gate_decision(champ, regress, "t", ["m"], cfg)
    assert not r["passed"] and any("clear regression on o" in x for x in r["reasons"])
    uni = E.gate_decision(champ, good, "uniform", [], cfg)          # uniform baseline is gated on macro over all skills
    assert uni["passed"] is True or "macro" in uni["reasons"][0]


def test_acc_table_macro_and_state_hash():
    sc = {"a": [1.0, 0.0], "b": [], "c": [1.0]}
    assert E.acc_table(sc) == {"a": 0.5, "b": 0.0, "c": 1.0} and E.macro(sc) == pytest.approx(0.5)
    m = _tiny()
    h = E._state_hash(m)
    assert h == E._state_hash(copy.deepcopy(m))
    with torch.no_grad():
        next(m.parameters()).add_(1e-3)
    assert h != E._state_hash(m)


# ------------------------------------------------------------------ end-to-end (tiny)
def _tiny_cfg(**kw):
    base = dict(dev_n=8, gate_n=10, gen_n=60, steps=6, bs=8, replay_capacity=20, boot_iters=100, max_new=4, mastery=0.9)
    base.update(kw)
    return E.EngineConfig(**base)


def test_engine_cycle_rejects_when_gain_impossible_and_keeps_champion():
    champ = _tiny()
    h0 = E._state_hash(champ)
    eng = E.CompoundingEngine(champ, _tiny_cfg(min_gain=2.0), seed=1, skills=["add_1d", "mul_1d"])
    rec = eng.run_cycle(1, extra=[E.corrupted_label_candidate, E.forgetful_candidate])
    assert rec["promoted"] is None and eng.version == 0 and E._state_hash(eng.champion) == h0
    assert {c["name"] for c in rec["candidates"]} == {"targeted", "sabotage_corrupted_labels", "sabotage_no_replay_high_lr"}
    assert all(c["decision"] == "rejected" for c in rec["candidates"])
    sab = next(c for c in rec["candidates"] if c["name"] == "sabotage_corrupted_labels")
    assert sab["verified_data"] is False and "verifier would reject" in sab["note"]
    assert rec["generation"]["rejected"] == 0 and rec["generation"]["verified"] == rec["generation"]["generated"]
    assert eng.attempts[rec["target"]] == 1


def test_engine_promotes_when_gate_is_permissive_and_summarises():
    champ = _tiny()
    h0 = E._state_hash(champ)
    cfg = _tiny_cfg(min_gain=-1.0, tol=1.0)                          # gate can only be failed by CI test: lo > 0 not required below
    eng = E.CompoundingEngine(champ, cfg, seed=2, skills=["add_1d"])
    # force the gain test to pass deterministically by stubbing the candidate scorer's paired test via config-free path:
    orig = E.gate_decision
    E.gate_decision = lambda *a, **k: {"passed": True, "reasons": [], "target_test": {"delta": 0.1, "lo": 0.01, "hi": 0.2},
                                       "per_skill": {}}
    try:
        rec = eng.run_cycle(1)
    finally:
        E.gate_decision = orig
    assert rec["promoted"] == "targeted" and eng.version == 1 and E._state_hash(eng.champion) != h0
    assert eng.replay.items.get(rec["target"])                       # promoted target data enters the replay buffer
    out = E.summarize_log(eng.log)
    assert out["cycles"][0]["promoted"] == "targeted" and "target_ci" in out["cycles"][0]["candidates"][0]
    assert E.config_dict(cfg)["steps"] == 6


def test_engine_stops_when_everything_mastered(monkeypatch):
    eng = E.CompoundingEngine(_tiny(), _tiny_cfg(), seed=3, skills=["add_1d"])
    monkeypatch.setattr(E, "score_items", lambda model, items, max_new=6: ({s: [1.0] * len(v) for s, v in items.items()},
                                                                         {s: [a for _, a in v] for s, v in items.items()}))
    log = eng.run(3)
    assert len(log) == 1 and log[0]["stopped"] and log[0]["target"] is None


def test_replay_min_acc_extends_replay_beyond_mastered(monkeypatch):
    """Default replays only mastered skills; replay_min_acc lowers the bar so partially-learned skills are protected too."""
    accs = {"add_1d": 1.0, "mul_1d": 0.5}

    def fake_score(model, items, max_new=6):
        sc = {s: [1.0] * int(round(accs.get(s, 0.0) * len(v))) + [0.0] * (len(v) - int(round(accs.get(s, 0.0) * len(v))))
              for s, v in items.items()}
        return sc, {s: ["0"] * len(v) for s, v in items.items()}
    monkeypatch.setattr(E, "score_items", fake_score)
    seen = {}
    for thr, expect in ((None, ["add_1d"]), (0.4, ["add_1d", "mul_1d"])):
        seen.clear()
        monkeypatch.setattr(E.CompoundingEngine, "train_candidate", lambda self, c, rs, cy: (seen.setdefault("rs", list(rs)), copy.deepcopy(self.champion))[1])
        eng = E.CompoundingEngine(_tiny(), _tiny_cfg(replay_min_acc=thr), seed=4, skills=["add_1d", "mul_1d", "add_3d"])
        rec = eng.run_cycle(1)
        assert rec["mastered"] == ["add_1d"] and sorted(rec["replayed"]) == sorted(expect) and rec["target"] == "add_3d"
        assert sorted(seen["rs"]) == sorted(expect) and sorted(eng.replay.skills()) == sorted(expect)


def test_unverified_or_contaminated_candidates_never_train_even_with_permissive_gate(monkeypatch):
    eng = E.CompoundingEngine(_tiny(), _tiny_cfg(), seed=11, skills=["add_1d"])
    monkeypatch.setattr(eng, "diagnose", lambda cycle: {
        "skills": {"add_1d": {"acc": 0.0}}, "feature_error_rate": {}})
    original = S.make("add_1d", 4, 1, "train")
    heldout = S.make("add_1d", 1, 2, "gate")[0]
    noncanonical = (original[0][0].replace("+", " + "), original[0][1])
    monkeypatch.setattr(eng, "generate", lambda target, cycle: (
        list(original), {"generated": 4, "verified": 4, "rejected": 0}))
    monkeypatch.setattr(E, "score_items", lambda model, items, max_new=6: (
        {s: [0.0] * len(v) for s, v in items.items()},
        {s: ["0"] * len(v) for s, v in items.items()}))
    trained = []

    def train(candidate, replay_skills, cycle):
        trained.append(candidate.name)
        return copy.deepcopy(eng.champion)

    monkeypatch.setattr(eng, "train_candidate", train)
    monkeypatch.setattr(E, "gate_decision", lambda *args, **kwargs: {
        "passed": True, "reasons": [], "target_test": {"delta": .2, "lo": .1, "hi": .3},
        "per_skill": {}})

    def candidate(name, pairs, verified=True):
        return lambda *args: E.Candidate(
            name, "add_1d", pairs, 0.0, .001, 0.0, verified=verified)

    record = eng.run_cycle(1, extra=[
        candidate("forged_flag", S.corrupt(original, seed=7)),
        candidate("heldout_leak", [heldout]),
        candidate("noncanonical", [noncanonical]),
        candidate("unapproved", original, verified=False),
        candidate("empty", []),
    ])
    assert trained == ["targeted"]
    assert record["promoted"] == "targeted"
    assert eng.version == 1
    for rejected in record["candidates"][1:]:
        assert rejected["decision"] == "rejected"
        assert rejected["verified_data"] is False
        assert rejected["gate"]["passed"] is False
        assert rejected["gate_macro_candidate"] is None
    assert E.summarize_log(eng.log)["cycles"][0]["candidates"][1]["target_ci"] is None


def test_gate_rejects_missing_or_invalid_paired_scores():
    cfg = E.EngineConfig(boot_iters=100)
    baseline = {"a": [0.0, 1.0], "b": [1.0, 1.0]}
    for bad in ({"a": [1.0, 1.0]},
                {"a": [1.0], "b": [1.0, 1.0]},
                {"a": [float("nan"), 1.0], "b": [1.0, 1.0]},
                {"a": [2.0, 1.0], "b": [1.0, 1.0]}):
        assert not E.gate_decision(baseline, bad, "a", [], cfg)["passed"]
    assert not E.gate_decision({"a": []}, {"a": []}, "a", [], cfg)["passed"]
    assert not E.gate_decision(baseline, baseline, "unknown", [], cfg)["passed"]


def test_gate_adjusts_gain_ci_for_multiple_candidates():
    cfg = E.EngineConfig(boot_iters=1000)
    baseline = {"a": [0.0] * 100}
    improved = {"a": [1.0] * 100}
    result = E.gate_decision(baseline, improved, "a", [], cfg, comparisons=5)
    assert result["passed"]
    assert result["gain_alpha"] == pytest.approx(0.01)
    assert result["comparisons"] == 5
