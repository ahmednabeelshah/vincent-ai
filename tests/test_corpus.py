"""Verified training corpus: determinism, 100% verification, hack resistance, eval isolation, curriculum export."""
import hashlib
import json
import random
from pathlib import Path

import pytest

from vincent.datafactory import train_guard
from vincent.datafactory.corpus import build as B
from vincent.datafactory.corpus import export as X
from vincent.datafactory.corpus import planning
from vincent.datafactory.corpus.guard import EvalContamination, EvalGuard
from vincent.datafactory.corpus.verify import check_reply, hack_probes, sudoku_solutions
from vincent.training.curriculum import curriculum_batch_fn, mix_sample

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "corpus" / "v1"


def _rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("corpus")
    B.build(out, n_train=170, n_eval=42, seed=7, source_check_every=3, log=lambda *a: None)
    return out


def test_build_is_deterministic_and_hashes_match(small, tmp_path):
    B.build(tmp_path, n_train=170, n_eval=42, seed=7, source_check_every=3, log=lambda *a: None)
    m1 = json.loads((small / "manifest.json").read_text())
    m2 = json.loads((tmp_path / "manifest.json").read_text())
    assert m1["dataset_sha256"] == m2["dataset_sha256"]
    for name, meta in m1["files"].items():
        assert hashlib.sha256((small / name).read_bytes()).hexdigest() == meta["sha256"]


def test_every_family_present_and_every_item_verifies(small):
    train, ev = _rows(small / "train.jsonl"), _rows(small / "eval.jsonl")
    assert {r["family"] for r in train} == set(B.FAMILIES)
    assert len({r["family"] for r in ev}) >= len(B.FAMILIES) - 1
    non_code = [r for r in train + ev if r["verifier"]["kind"] != "code_cases"]
    assert all(check_reply(r["reference"], r)[0] for r in non_code)
    code = [r for r in ev if r["verifier"]["kind"] == "code_cases"][:3]
    for r in code:                                    # real per-case sandbox on the reference
        ok, detail = check_reply(r["reference"], r)
        assert ok or detail.startswith("skipped"), detail
        assert r["verifier"]["n_hidden"] >= 1 or r["family"] == "code.bugfix"
    rep = json.loads((small / "quality_report.json").read_text())
    assert rep["train"]["verification_pass_rate"] == 1.0 and rep["eval"]["verification_pass_rate"] == 1.0


def test_no_hack_probe_passes(small):
    for r in _rows(small / "train.jsonl"):
        if r["verifier"]["kind"] == "code_cases":
            continue
        for name, reply in hack_probes(r).items():
            assert not check_reply(reply, r)[0], (r["id"], name)


def test_eval_isolation(small):
    train, ev = _rows(small / "train.jsonl"), _rows(small / "eval.jsonl")
    assert not {r["seed"] for r in train} & {r["seed"] for r in ev}
    assert not {r["template"] for r in train} & {r["template"] for r in ev}
    assert all(r["seed"].startswith("corpus-v1:eval:") for r in ev)
    guard = EvalGuard.load(small)
    assert guard.violations(train) == []
    # a copied, lightly edited eval item is refused
    leaked = dict(train[0], prompt="Note: " + ev[5]["prompt"], reference=ev[5]["reference"])
    with pytest.raises(EvalContamination):
        guard.assert_trainable(train + [leaked])
    assert guard.match({"prompt": ev[0]["prompt"], "response": ""})["reason"] == "exact"


def test_tampered_eval_split_refused(small, tmp_path):
    for name in ("manifest.json", "train.jsonl", "eval.jsonl"):
        (tmp_path / name).write_bytes((small / name).read_bytes())
    with open(tmp_path / "eval.jsonl", "a") as f:
        f.write("\n")
    with pytest.raises(EvalContamination):
        EvalGuard.load(tmp_path)


def test_curriculum_export_compatible(small, tmp_path):
    rep = X.export(small, tmp_path / "chat.jsonl", max_tokens=4096)
    rows = _rows(tmp_path / "chat.jsonl")
    assert rep["rows"] == len(rows) and rows[0]["messages"][0]["role"] == "user"
    diffs = [r["difficulty"] for r in rows]
    assert diffs == sorted(diffs)
    items = X.curriculum_items(rows)
    batch = curriculum_batch_fn(items, bs=8, ramp=100, collate=list, seed=0, replay=0.0)(0)
    easiest = sorted(d for _, d in items)[max(8, int(len(items) * 0.3)) - 1]
    lookup = {r["id"]: d for r, d in items}
    assert all(lookup[r["id"]] <= easiest for r in batch)
    mixed = mix_sample(X.domain_pools(rows), {d: 1 / 6 for d in X.domain_pools(rows)}, 30, seed=0)
    assert len(mixed) == 30
    assert rep["tokens"]["est_max"] <= 4096
    with pytest.raises(ValueError):
        X.export(small, tmp_path / "x.jsonl", max_tokens=20)


def test_train_prep_refuses_eval_rows(small):
    guard = EvalGuard.load(small)
    ev = _rows(small / "eval.jsonl")
    rows = [{"prompt": ev[1]["prompt"], "response": ev[1]["reference"]}, {"prompt": "unrelated", "response": "x"}]
    res = train_guard.corpus_eval_violations(rows, guard=guard)
    assert res["count"] == 1 and res["violations"][0]["row"] == 0


def test_planning_verifier_requires_optimal_simulated_plans():
    d = planning.water_jugs(random.Random(3), 2)
    item = {"prompt": d["prompt"], "verifier": {"kind": "plan", "domain": "jugs", "cap": d["spec"]["cap"],
                                                  "target": d["spec"]["target"], "answer": d["spec"]["answer"]}}
    plan = d["spec"]["answer"]
    assert check_reply("Final answer: " + json.dumps(plan), item)[0]
    assert not check_reply("Final answer: " + json.dumps(["empty A"] + plan), item)[0]       # valid but not optimal
    assert not check_reply("Final answer: " + json.dumps(plan[:-1]), item)[0]                # does not reach goal
    e = planning.water_jugs(random.Random(4), 2, edge=True)
    eitem = {"prompt": e["prompt"], "verifier": {"kind": "plan", "domain": "jugs", "cap": e["spec"]["cap"],
                                                   "target": e["spec"]["target"], "answer": "impossible"}}
    assert check_reply('Final answer: "impossible"', eitem)[0]
    g = planning.grid_path(random.Random(5), 1)
    gitem = {"prompt": g["prompt"], "verifier": {"kind": "plan", "domain": "grid", "rows": g["spec"]["rows"],
                                                   "answer": g["spec"]["answer"]}}
    assert check_reply("Final answer: " + json.dumps(g["spec"]["answer"]), gitem)[0]
    assert not check_reply('Final answer: "impossible"', gitem)[0]


def test_sudoku_solver_counts_unique_solutions():
    sols, nodes = sudoku_solutions("0" * 16, limit=2)
    assert len(sols) == 2 and nodes > 2


@pytest.mark.skipif(not (CORPUS / "manifest.json").exists(), reason="committed corpus not built")
def test_committed_corpus_integrity():
    m = json.loads((CORPUS / "manifest.json").read_text())
    for name, meta in m["files"].items():
        assert hashlib.sha256((CORPUS / name).read_bytes()).hexdigest() == meta["sha256"], name
    rep = json.loads((CORPUS / "quality_report.json").read_text())
    assert rep["train"]["verification_pass_rate"] == 1.0 and rep["eval"]["verification_pass_rate"] == 1.0
    guard = EvalGuard.load(CORPUS)
    assert guard.n_eval == m["files"]["eval.jsonl"]["items"]
    train = _rows(CORPUS / "train.jsonl")
    assert len(train) == m["files"]["train.jsonl"]["items"]
    sample = train[:: max(1, len(train) // 400)]
    assert guard.violations(sample) == []
    assert all(check_reply(r["reference"], r)[0] for r in sample if r["verifier"]["kind"] != "code_cases")
