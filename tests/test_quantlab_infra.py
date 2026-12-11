"""quantlab data infrastructure: hard negatives, counterfactuals, error detection, self-correction, adversarial
items, curriculum, dedupe, contamination refusal and an end-to-end small build."""
from __future__ import annotations

import json
import random
from fractions import Fraction
from pathlib import Path

import pytest

from vincent.quant.evaluation.contamination import ContaminationRefused
from vincent.quantlab import dedupe as DD
from vincent.quantlab.abstain import decode_params
from vincent.quantlab.build import BuildConfig, _row, build
from vincent.quantlab.families import FAMILIES, variants
from vincent.quantlab.infra import (ERROR_TYPES, adversarial, base_item, counterfactual, curriculum_order,
                                    error_detection, self_correction)
from vincent.quantlab.verifier import reverify, verify_reply

ROOT = Path(__file__).resolve().parents[1]


def _first(gen, fam, seed=0, split="train"):
    rng = random.Random(seed)
    for _ in range(30):
        it = gen(FAMILIES[fam], rng, split)
        if it is not None:
            return it
    raise AssertionError("generator kept returning None")


def test_hard_negatives_have_types_and_fail():
    n_types = set()
    for name, fam in FAMILIES.items():
        rng = random.Random(name)
        for _ in range(8):
            it = base_item(fam, rng, "train")
            for n in it.meta.get("hard_negatives", []):
                n_types.add(n["error_type"])
                assert n["answer"] != it.answer
                assert not verify_reply(it, f"ANSWER: {n['answer']}").correct
    assert {"SIGN_ERROR", "UNIT_SCALE", "ANNUALIZATION_ERROR", "OFF_BY_ONE", "MISSING_TERM", "INVERTED_RATIO",
            "WRONG_FORMULA"} <= n_types


@pytest.mark.parametrize("fam", ["ql_prob", "ql_perf", "ql_book", "ql_sizing", "ql_stats"])
def test_counterfactual_one_change_recomputed(fam):
    it = _first(counterfactual, fam)
    cf = it.meta["counterfactual"]
    base = decode_params(cf["base_params"])
    new = decode_params(it.meta["params"])
    assert [k for k in set(base) | set(new) if base.get(k) != new.get(k)] == [cf["changed"]]
    assert it.answer != cf["base_answer"]
    assert "Scenario A" in it.prompt and "Scenario B" in it.prompt
    v = variants()[it.meta["variant"]]
    assert v.solve(new).answer == it.answer and v.solve(base).answer == cf["base_answer"]
    assert reverify(it)[0]


def test_error_detection_planted_error_labelled():
    for fam in ("ql_perf", "ql_vol", "ql_prob", "ql_exec"):
        it = _first(error_detection, fam, seed=3)
        pe = it.meta["planted_error"]
        assert it.answer == pe["error_type"] and it.answer in ERROR_TYPES
        assert f"Therefore the result is {pe['draft_answer']}." in it.prompt
        assert pe["draft_answer"] != pe["correct_answer"]
        assert verify_reply(it, f"ANSWER: {it.answer}").correct
        other = next(e for e in ERROR_TYPES if e != it.answer)
        assert not verify_reply(it, f"ANSWER: {other}").correct
        ok, why = reverify(it)
        assert ok, why


def test_self_correction_answer_is_correct_value():
    wrong_drafts = 0
    for seed in range(12):
        it = _first(self_correction, "ql_sizing", seed=seed)
        d = it.meta["draft"]
        wrong_drafts += not d["correct"]
        if not d["correct"]:
            assert d["draft_answer"] != it.answer
            assert not verify_reply(it, f"ANSWER: {d['draft_answer']}").correct
        assert verify_reply(it, it.reference).correct and reverify(it)[0]
    assert 0 < wrong_drafts < 12


def test_adversarial_answer_unchanged():
    modes = set()
    for seed in range(10):
        it = _first(adversarial, "ql_port", seed=seed)
        a = it.meta["adversarial"]
        modes.add(a["mode"])
        assert a["text"] in it.prompt
        if a["mode"] == "misleading":
            assert a["claimed"] != it.answer and not verify_reply(it, f"ANSWER: {a['claimed']}").correct
        assert reverify(it)[0]
    assert modes == {"distractor", "misleading"}


def test_curriculum_order():
    rows = [_row(base_item(FAMILIES[f], random.Random(i), "train"), "train") for i, f in enumerate(sorted(FAMILIES) * 2)]
    out = curriculum_order(rows, 1)
    d = [r["meta"]["difficulty"] for r in out]
    assert d == sorted(d) and [r["meta"]["curriculum_rank"] for r in out] == list(range(len(out)))


def test_dedupe_exact_numeric_params_cross_split():
    it = base_item(FAMILIES["ql_calib"], random.Random(1), "train")
    r1 = _row(it, "train")
    r_same = json.loads(json.dumps(r1))
    r_reworded = json.loads(json.dumps(r1))
    r_reworded["messages"][1]["content"] = "Reworded: " + r1["messages"][1]["content"].upper()
    r_reworded["meta"]["params"] = {"x": "1"}
    r_eval = json.loads(json.dumps(r1))
    r_eval["meta"]["split"] = "test_ood"
    out, st = DD.dedupe_splits({"train": [r1, r_same, r_reworded], "validation": [], "test_ood": [r_eval]})
    assert len(out["test_ood"]) == 1 and out["train"] == []
    assert st["dropped"]["train"]["exact_cross"] == 2 and st["dropped"]["train"]["numeric_cross"] == 1


def test_build_small_end_to_end(tmp_path):
    cfg = BuildConfig(n_train=120, n_validation=30, n_test_ood=40, seed=5)
    man = build(tmp_path / "q", cfg, log=lambda *a: None)
    for s in ("train", "validation", "test_ood"):
        f = tmp_path / "q" / f"{s}.jsonl"
        import hashlib
        assert hashlib.sha256(f.read_bytes()).hexdigest() == man["files"][s]["sha256"]
        rows = [json.loads(x) for x in f.read_text().splitlines()]
        assert len(rows) == man["files"][s]["rows"] == {"train": 120, "validation": 30, "test_ood": 40}[s]
        for r in rows:
            assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
            assert r["messages"][2]["content"].splitlines()[-1].startswith("ANSWER: ")
            assert r["meta"]["split"] == s
    assert all(r["passed"] for r in man["contamination"]["frozen"].values())
    assert all(r["passed"] for r in man["contamination"]["internal_ood"].values())
    assert man["reverification"]["failures"] == 0
    train = [json.loads(x) for x in (tmp_path / "q" / "train.jsonl").read_text().splitlines()]
    assert not any(r["meta"].get("holdout_variant") for r in train)
    d = [r["meta"]["difficulty"] for r in train]
    assert d == sorted(d)
    assert "not" in man["disclaimer"].lower() and "profitab" in man["disclaimer"].lower()


def test_build_refuses_contaminated(tmp_path):
    frozen = json.loads((ROOT / "data/quant/eval/frozen_test_v1/items.jsonl").read_text().splitlines()[0])["item"]
    leak = {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": frozen["prompt"]},
                         {"role": "assistant", "content": frozen["reference"]}],
            "meta": {"id": "leak-1", "family": "ql_injected", "kind": "base", "difficulty": 1, "variant": "x",
                     "params": {"leak": "1"}, "split": "train"}}
    out = tmp_path / "q"
    with pytest.raises(ContaminationRefused):
        build(out, BuildConfig(n_train=40, n_validation=10, n_test_ood=10, seed=9), extra_rows={"train": [leak]},
              log=lambda *a: None)
    assert not (out / "train.jsonl").exists() and not (out / "manifest.json").exists()
    assert not any(p.name.startswith(".q.staging") for p in tmp_path.iterdir())
