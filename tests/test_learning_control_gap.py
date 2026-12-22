"""Gap study: token classes, compounding model, matched mechanisms and their nulls, leakage, and the analysis of the real v3.1 pilot. CPU only."""
import json
import random
from pathlib import Path

import pytest
import torch

from vincent.learning_control import control as C
from vincent.learning_control import gap as G
from vincent.learning_control import mechanisms as M
from vincent.learning_control import traces
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

ROOT = Path(__file__).resolve().parents[1]
OBS = json.loads((ROOT / "tests" / "fixtures" / "learning_control_v31_observed.json").read_text())


@pytest.fixture(scope="module")
def env():
    torch.set_num_threads(1)
    tok = get_tokenizer()
    enc = C.ControlEncoder(tok, "digit", "trace", max_len=250)
    encl = C.ControlEncoder(tok, "digit", "letter", max_len=250)
    data = G.build_data(5, 200)
    base = build_testbed(tok, digit_token_ids(tok), seed=5, max_seq_len=256).base
    model = M.ControlLM(base, [])
    return {"tok": tok, "enc": enc, "encl": encl, "data": data, "model": model, "cm": G.ClassMap(enc)}


def test_choice_aux_is_not_repeated_and_nulls_pair_up():
    assert "choice_aux" not in G.MODES
    assert set(G.NULL_OF.values()) <= set(G.MODES) and set(G.NULL_OF) <= set(G.MODES)
    assert set(G.TARGET) == set(G.MODES) - {"control"}


def test_token_classes_are_consistent(env):
    cm, enc = env["cm"], env["enc"]
    for t in env["data"]["train"][:40]:
        e = cm.get(t, 1)
        if e is None:
            continue
        classes = [c for c in e["cls"] if c >= 0]
        assert classes.count(3) == 1 and e["cls"][e["letter_pos"]] == 3
        assert all(e["labels"][p] != -100 for p, c in enumerate(e["cls"]) if c >= 0)
        nums = set(__import__("re").findall(r"\d+", t["source"]))
        p = 0
        while p < len(e["cls"]):
            if e["cls"][p] in (1, 2):
                q = p
                while q < len(e["cls"]) and e["cls"][q] == e["cls"][p]:
                    q += 1
                run = "".join(enc.tok.decode([e["input_ids"][m]], skip_special_tokens=False).strip() for m in range(p, q))
                assert run.isdigit() and ((run in nums) == (e["cls"][p] == 1))
                p = q
            else:
                p += 1


def test_class_cache_never_confuses_task_sets_with_equal_ids(env):
    """traces.generate numbers ids from 0 in every set: train[0] and wide[0] share an id but not a program. The cache must not mix them."""
    d, cm = env["data"], env["cm"]
    a, b = d["train"][0], d["wide"][0]
    assert a["id"] == b["id"] and a["source"] != b["source"]
    ea, eb = cm.get(a, 0), cm.get(b, 0)
    assert ea["input_ids"] != eb["input_ids"] and ea is not eb
    assert cm.get(a, 0) is ea and cm.get(b, 0) is eb


def test_class_shares_sum_to_one(env):
    sh = G.class_shares(env["cm"], env["data"]["wide"][:16])
    assert abs(sum(sh["share"].values()) - 1.0) < 1e-3 and sh["rows"] > 0


def test_compounding_math_closed_forms():
    assert G.predicted_exact([[10, 0, 0, 0]], (0.9, 0.5, 0.5, 0.5)) == pytest.approx(0.9 ** 10)
    assert G.predicted_exact([[2, 3, 0, 1]], (0.9, 0.5, 0.5, 0.25)) == pytest.approx(0.81 * 0.125 * 0.25)
    assert G.content_accuracy_lower_bound(0.85, {"template": 0.7}) == pytest.approx(0.5)
    assert G.content_accuracy_lower_bound(0.6, {"template": 0.7}) == 0.0
    need = G.required_content_accuracy([[10, 5, 5, 1]], 0.1)
    assert G.predicted_exact([[10, 5, 5, 1]], (0.99, need, need, need)) == pytest.approx(0.1, abs=1e-3)
    assert G.required_content_accuracy([[10, 5, 5, 1]], 0.9999) is None
    assert G.binom_two_sided_p(25, 100, 0.25) == 1.0 and G.binom_two_sided_p(50, 100, 0.25) < 1e-6
    lo, hi = G.wilson(58, 236)
    assert lo < 58 / 236 < hi


def test_real_v31_gap_analysis_facts():
    a = G.analyze_v31(OBS)
    assert a["reconstruction"]["within_one_task"] and a["reconstruction"]["task_difference"] in (0, 1)
    s = a["states"]
    assert abs(sum(a["class_share"].values()) - 1.0) < 1e-3
    # a predictor that learned only the fixed text already scores the format baseline; the control sits just above it, the repair arm barely above
    assert a["format_only_token_accuracy"] == a["class_share"]["template"] > 0.6
    assert 0 < s["control"]["margin_over_format_only"] < 0.08 and 0 < s["repair"]["margin_over_format_only"] < s["control"]["margin_over_format_only"]
    assert s["step0"]["token_accuracy"] < a["format_only_token_accuracy"]
    # exact generation needs far more than the observed content accuracy; observed 0 exact rows is what the compounding model predicts
    assert a["predicted_exact_if_content_accuracy_equals"]["0.17"] < 0.001
    assert a["required_content_accuracy_for_exact"]["0.1"] > 0.7
    for st in s.values():
        assert st["letter_given_gold"]["p_vs_chance_0.25"] > 0.5      # answer letter given the gold trace is indistinguishable from chance
    assert a["native_throughput"]["seconds_for_48000_examples"] > 100000


def _grads_ok(model):
    gs = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    return bool(gs) and all(torch.isfinite(g).all() for g in gs) and any(float(g.abs().sum()) > 0 for g in gs)


def test_control_mode_equals_the_base_trainer_loss(env):
    d, enc, cm, model = env["data"], env["enc"], env["cm"], env["model"]
    tasks, rots = d["train"][:4], [0, 1, 2, 3]
    base = C.ControlTrainer(model, enc, lr=1e-3, bs=4, seed=5)
    gap = G.GapTrainer(model, enc, cm, "control", lr=1e-3, bs=4, seed=5)
    model.eval()
    assert torch.allclose(base._loss(tasks, rots), gap._loss(tasks, rots), atol=1e-6)


def test_every_mode_trains_and_backpropagates(env):
    d, enc, cm = env["data"], env["enc"], env["cm"]
    tasks, rots = d["train"][:3], [0, 1, 2]
    for mode in G.MODES:
        base = build_testbed(env["tok"], digit_token_ids(env["tok"]), seed=5, max_seq_len=256).base
        model = M.ControlLM(base, [])
        tr = G.GapTrainer(model, enc, cm, mode, lr=1e-3, bs=3, seed=5, extra_pool=d["pool"], enc_letter=env["encl"])
        model.train()
        loss = tr._loss(tasks, rots)
        assert torch.isfinite(loss), mode
        loss.backward()
        assert _grads_ok(model), mode


def test_weighting_and_its_shuffled_null_share_the_weight_multiset(env):
    d, enc, cm, model = env["data"], env["enc"], env["cm"], env["model"]
    rows = [cm.get(t, 0) for t in d["train"][:6]]
    rows = [r for r in rows if r is not None]
    x = G._pad(rows, enc, "input_ids", enc.pad)
    w = G.GapTrainer(model, enc, cm, "W", lr=1e-3, bs=4, seed=1)._weights(rows, x)
    ws = G.GapTrainer(model, enc, cm, "Wshuf", lr=1e-3, bs=4, seed=1)._weights(rows, x)
    moved = 0
    for i, r in enumerate(rows):
        pos = [p for p, c in enumerate(r["cls"]) if c >= 0]
        a, b = sorted(float(w[i, p]) for p in pos), sorted(float(ws[i, p]) for p in pos)
        assert a == b and {round(v, 5) for v in a} <= {0.2, 1.0} and round(min(a), 5) == 0.2
        assert all(float(w[i, p]) == pytest.approx(0.2 if r["cls"][p] == 0 else 1.0, abs=1e-6) for p in pos)
        moved += int(any(float(w[i, p]) != float(ws[i, p]) for p in pos))
    assert moved >= len(rows) - 1                   # the null places the same weights on other positions


def test_lookup_curriculum_and_its_label_shuffled_null(env):
    d, enc, cm = env["data"], env["enc"], env["cm"]
    t = d["train"][0]
    lk = G.lookup_task(t)
    assert lk["source"] == f"print({t['value']})" and lk["answer_index"] == t["answer_index"] and lk["trace"] == f"ans={t['value']}"
    e = G.ClassMap_for(enc, "lk-test").get(lk, 0)
    assert e is not None and len(e["input_ids"]) < len(cm.get(t, 0)["input_ids"])
    rng = random.Random(0)
    labels = {G.lookup_task(t, rng)["answer_index"] for _ in range(60)}
    assert labels == {0, 1, 2, 3}                    # null: the label is uninformative
    assert G.ClassMap_for(enc, "lk-test") is G.ClassMap_for(enc, "lk-test")


def test_scheduled_sampling_changes_only_response_inputs_and_null_uses_response_vocab(env):
    d, enc, cm = env["data"], env["enc"], env["cm"]
    base = build_testbed(env["tok"], digit_token_ids(env["tok"]), seed=5, max_seq_len=256).base
    model = M.ControlLM(base, [])
    seen = {}
    orig = model.forward

    def spy(x, **kw):
        seen.setdefault("x", []).append(x.clone())
        return orig(x, **kw)

    model.forward = spy
    tasks, rots = d["train"][:4], [0, 1, 2, 3]
    for mode in ("S", "Snoise"):
        seen.clear()
        tr = G.GapTrainer(model, enc, cm, mode, lr=1e-3, bs=4, seed=3, q=0.5)
        model.train()
        tr._loss(tasks, rots)
        rows = [cm.get(t, r) for t, r in zip(tasks, rots)]
        rows = [r for r in rows if r is not None]
        x0 = G._pad(rows, enc, "input_ids", enc.pad)
        x1 = seen["x"][-1]
        changed = x1 != x0
        resp = torch.zeros_like(changed)
        for i, r in enumerate(rows):
            for p, c in enumerate(r["cls"]):
                resp[i, p] = c >= 0
        assert not bool((changed & ~resp).any()), mode           # prompt tokens are never touched
        assert 0 < int(changed.sum()) < int(resp.sum()), mode
        if mode == "Snoise":
            assert set(x1[changed].tolist()) <= set(tr.resp_vocab)


def test_retention_pool_and_eval_sets_never_share_programs():
    d = G.build_data(7, 300)
    src = lambda ts: {t["source"] for t in ts}
    sets = {k: src(v) for k, v in d.items()}
    # ev_v2 and dev_small are both evaluation only (they overlap each other by design of the v2 generator); nothing trained on may overlap any of them
    trained_on = ("train", "pool")
    for a in trained_on:
        for b in ("ev_v2", "dev_small", "wide"):
            assert not (sets[a] & sets[b]), (a, b)
    assert not (sets["train"] & sets["pool"]) and not (sets["wide"] & sets["ev_v2"]) and not (sets["wide"] & sets["dev_small"])
    assert len(d["pool"]) >= 64


def test_greedy_generation_first_divergence_equals_the_teacher_forced_first_error(env):
    """The identity behind the exactness claim: free running divergence class == teacher forced first error class, row by row (distribution here)."""
    cm, model = env["cm"], env["model"]
    tasks = env["data"]["wide"][:3]
    tf = G.tf_class_metrics(model, cm, tasks)
    fr = G.free_run(model, cm, tasks, max_new=30)
    assert fr["first_divergence_share"]["early_stop"] == 0 and fr["first_divergence_share"]["overrun"] == 0
    for c in G.CLASSES:
        assert fr["first_divergence_share"][c] == pytest.approx(tf["first_error_share"][c], abs=1e-4), c
    assert fr["exact_free"] == tf["exact_tf"]


def test_committed_analysis_file_is_what_the_code_computes():
    committed = json.loads((ROOT / "docs" / "research_intelligence" / "LEARNING_CONTROL_GAP_ANALYSIS_20261222.json").read_text())
    assert committed == json.loads(json.dumps(G.analyze_v31(OBS)))
