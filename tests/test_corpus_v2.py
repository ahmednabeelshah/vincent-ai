"""Corpus v2: independent oracles, hack resistance, self-correction flaws, signature cap, strict eval separation,
provenance regeneration, curriculum schedules, and the committed data/corpus/v2 artefacts."""
import ast
import hashlib
import json
import random
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

from vincent.datafactory.corpus import diversity, guard as G
from vincent.datafactory.corpus.v2 import build as B2, curriculum as C, oracles
from vincent.datafactory.corpus.verify import check_numeric, check_reply, hack_probes
from vincent.training.curriculum import curriculum_batch_fn

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "data" / "corpus" / "v2"
CHEAP = [f for f in B2.V2 if f not in ("algo.code", "swe.module")]


def _rows(p):
    return [json.loads(x) for x in Path(p).read_text().splitlines() if x.strip()]


def test_oracles_import_no_generator():
    tree = ast.parse((ROOT / "vincent/datafactory/corpus/v2/oracles.py").read_text())
    banned = {"math_adv", "algos", "science", "swe", "logic", "planning", "compose", "selfcorrect", "generators"}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not (set(mod.split(".")) & banned), mod
            assert not ({a.name for a in node.names} & banned), [a.name for a in node.names]
        if isinstance(node, ast.Import):
            for a in node.names:
                assert not (set(a.name.split(".")) & banned), a.name


@pytest.mark.parametrize("family", CHEAP)
def test_family_items_verified_and_hack_resistant(family):
    for i in range(12):
        v = B2.generate_v2(family, f"test:{family}:{i}", i % 5, B2.variant_for(family, i))
        ok, why = B2._oracle_ok(v)
        assert ok, (family, why, v["prompt"][:200])
        item = {"verifier": v["verifier"], "prompt": v["prompt"], "hash": "x"}
        assert check_reply(v["reference"], item)[0], (family, check_reply(v["reference"], item))
        for name, reply in hack_probes(item).items():
            assert not check_reply(reply, item)[0], (family, name)
        if "flawed_attempt" in v:
            assert not check_reply(v["flawed_attempt"], item)[0]


def test_oracle_catches_a_wrong_gold():
    v = B2.generate_v2("math2.combinatorics", "test:wrong", 2, "base")
    v["verifier"]["answer"] = str(Fraction(v["verifier"]["answer"]) + 1)
    assert not B2._oracle_ok(v)[0]
    s = B2.generate_v2("science2.physics", "test:wrong", 2, "base")
    s["oracle"]["args"][2] *= 1.001
    assert not B2._oracle_ok(s)[0]


def test_algo_and_swe_oracles_detect_wrong_expected():
    for fam in ("algo.code", "swe.module"):
        v = B2.generate_v2(fam, f"test:{fam}", 1, "base")
        assert B2._oracle_ok(v)[0]
        args = v["oracle"]["args"]
        pairs = args[-1]
        pairs[-1] = [pairs[-1][0], "definitely wrong"]
        assert not B2._oracle_ok(v)[0]


def test_numeric_verifier_units_and_tolerance():
    v = {"answer": "1/3", "unit": "m", "rel_tol": 1e-4}
    assert check_numeric("Final answer: 0.33333 m", v)[0]
    assert check_numeric("Final answer: 1/3", v)[0]
    assert not check_numeric("Final answer: 0.333 m", v)[0]
    assert not check_numeric("Final answer: 0.33333 km", v)[0]
    assert not check_numeric("Final answer: 0.33333 m\nFinal answer: 1 m", v)[0]


def test_plan2_accepts_any_optimal_plan_and_rejects_suboptimal():
    v = B2.generate_v2("planning2.hanoi", "test:hanoi", 3, "base")
    item = {"verifier": v["verifier"], "prompt": v["prompt"]}
    plan = v["verifier"]["answer"]
    assert check_reply("Final answer: " + json.dumps(plan), item)[0]
    assert not check_reply("Final answer: " + json.dumps([plan[0], plan[0][::-1]] + plan), item)[0]
    imp = B2.generate_v2("planning2.sliding", "test:imp", 1, "unreachable")
    assert imp["verifier"]["answer"] == "impossible"
    assert oracles.slide_optimum(tuple(imp["verifier"]["start"]), tuple(imp["verifier"]["goal"]), 3) is None


def test_signature_ignores_entities_but_not_structure():
    a = {"family": "f", "template": "t|frame:1", "prompt": "Amira has 3 apples and buys 5.", "verifier": {"kind": "math_exact", "answer": "8"}}
    b = dict(a, prompt="Bilal has 7 apples and buys 2.", template="t|frame:2")
    c = dict(a, prompt="Amira has 3 apples and sells 5.")
    assert diversity.signature(a) == diversity.signature(b) != diversity.signature(c)


@pytest.fixture(scope="module")
def small(tmp_path_factory):
    out = tmp_path_factory.mktemp("v2")
    fams = ["logic.zebra", "math2.calculus", "logic2.sat", "planning2.sliding", "selfcorrect.mixed", "algo.code"]
    B2.build(out, seed=5, budget=14, eval_budget=5, cap=3, eval_cap=1, patience=40, families=fams, log=lambda *a: None)
    return out


def test_small_build_invariants(small):
    m = json.loads((small / "manifest.json").read_text())
    for name, meta in m["files"].items():
        assert hashlib.sha256((small / name).read_bytes()).hexdigest() == meta["sha256"]
    tr, ev = _rows(small / "train.jsonl"), _rows(small / "eval.jsonl")
    assert tr and ev
    caps = Counter(r["signature"] for r in tr)
    assert max(caps.values()) <= 3
    assert max(Counter(r["signature"] for r in ev).values()) <= 1
    assert not ({r["hash"] for r in tr} & {r["hash"] for r in ev})
    assert not ({r["seed"] for r in tr} & {r["seed"] for r in ev})
    for r in tr + ev:
        p = r["provenance"]
        assert p["seed"] == r["seed"] and p["id"] == "repo:vincent-ai"
        assert p["external_text"] is False
        assert B2.regen_check(r)
    guard = G.MultiGuard([G.EvalGuard.load(G.DEFAULT_DIR), G.EvalGuard.load(small)], ["v1", "v2"])
    assert not guard.violations(tr)
    assert guard.match(ev[0])["split"] == "v2"
    sched = json.loads((small / "curricula" / "staged.json").read_text())
    ids = [i for s in ("sft", "rft", "grpo") for i in sched["stages"][s]]
    assert sorted(ids) == sorted(r["id"] for r in tr) and len(set(ids)) == len(ids)


def test_small_build_is_deterministic(small, tmp_path):
    fams = ["logic.zebra", "math2.calculus", "logic2.sat", "planning2.sliding", "selfcorrect.mixed", "algo.code"]
    B2.build(tmp_path, seed=5, budget=14, eval_budget=5, cap=3, eval_cap=1, patience=40, families=fams, log=lambda *a: None)
    a = json.loads((small / "manifest.json").read_text())["dataset_sha256"]
    assert a == json.loads((tmp_path / "manifest.json").read_text())["dataset_sha256"]


def test_curriculum_schedule_feeds_curriculum_batch_fn(small):
    items = C.load_schedule(small, "easy_to_hard")
    assert [d for _, d in items] == sorted(d for _, d in items) or len(items) < 2
    fn = curriculum_batch_fn(items, bs=4, ramp=4, collate=list, seed=0)
    assert len(fn(0)) == 4 and len(fn(3)) == 4


# ------------------------------------------------------------------ committed artefacts
needs_v2 = pytest.mark.skipif(not (V2 / "manifest.json").exists(), reason="data/corpus/v2 not built")


@needs_v2
def test_committed_v2_eval_hash_and_guard():
    m = json.loads((V2 / "manifest.json").read_text())
    assert hashlib.sha256((V2 / "eval.jsonl").read_bytes()).hexdigest() == m["files"]["eval.jsonl"]["sha256"]
    g = G.default_guard()
    assert isinstance(g, G.MultiGuard) and [n for n in g.names] == ["v1", "v2"]
    ev = _rows(V2 / "eval.jsonl")
    assert g.match(ev[len(ev) // 2])["split"] == "v2"
    v1_train = _rows(G.DEFAULT_DIR / "train.jsonl")
    assert not G.EvalGuard.load(V2).violations(v1_train[:3000])


@needs_v2
def test_committed_v2_train_if_present():
    m = json.loads((V2 / "manifest.json").read_text())
    path = V2 / "train.jsonl"
    if not path.exists():
        sample = _rows(V2 / "sample_train.jsonl")
        assert sample and all(r["split"] == "train" for r in sample)
        assert not G.default_guard().violations(sample)
        return
    assert hashlib.sha256(path.read_bytes()).hexdigest() == m["files"]["train.jsonl"]["sha256"]
    tr = _rows(path)
    assert max(Counter(r["signature"] for r in tr).values()) <= m["config"]["cap"]
    assert not G.default_guard().violations(random.Random(0).sample(tr, 2000))
