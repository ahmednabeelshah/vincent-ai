"""Tests for the scaled data factory (vincent.datafactory.scale) and verified generators (vincent.datafactory.generators)."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import ast  # noqa: E402
import json  # noqa: E402
import random  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from vincent.datafactory.generators import GENERATORS  # noqa: E402
from vincent.datafactory.generators import checks  # noqa: E402
from vincent.datafactory.generators.langid import detect  # noqa: E402
from vincent.datafactory.scale import (BenchmarkIndex, FactoryConfig, LSHIndex, Manifest, MinHashLSH, SourceRegistry,  # noqa: E402
                                       build, candidate_prob, diff, global_dedupe, next_version, optimal_params, run_shards,
                                       shard_of, shard_range, validate, verify_manifest)


def _draft(name, i):
    g = GENERATORS[name]
    return dict(g(random.Random(f"t:{name}:{i}"), 1 + i % 3), verifier=g.check)


def test_every_generator_verifies():
    assert len({g.domain for g in GENERATORS.values()}) >= 10
    for name in GENERATORS:
        recs = [_draft(name, i) for i in range(12)]
        outs = checks.verify_batch(recs)
        ok = sum(o.ok for o in outs)
        assert ok >= (8 if name == "code.bugfix" else 12), (name, [o.detail for o in outs if not o.ok])


def test_generators_deterministic():
    for name in GENERATORS:
        assert _draft(name, 3) == _draft(name, 3)


def test_checks_independent_of_generators():
    tree = ast.parse(Path(checks.__file__).read_text())
    mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)} | \
           {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    gen_mods = {"math_reasoning", "science", "coding", "logic_puzzles", "multilingual", "long_context", "instruction",
                "agentic", "structured", "base"}
    assert not any(m.split(".")[-1] in gen_mods for m in mods), mods


def test_checkers_reject_corruptions():
    r = _draft("math.word_problem", 1)
    bad = dict(r, response=r["response"].replace(r["spec"]["gold"] + "}", "999999}"))
    assert not checks.verify_one(bad).ok
    # wrong intermediate step, right final answer
    s = checks.check_steps("Step: 3 × 4 = 13.\nFinal answer: \\boxed{12}")
    assert s is not None
    kk = _draft("logic.knights_knaves", 2)
    flipped = kk["response"].replace("knight", "KNAVE").replace("knave", "knight").replace("KNAVE", "knave")
    assert not checks.verify_one(dict(kk, response=flipped)).ok
    code = _draft("code.synthesis", 0)
    assert not checks.verify_batch([dict(code, response="```python\ndef nope():\n    return 1\n```")])[0].ok
    tool = _draft("tool_use.function_call", 0)
    call = json.loads(tool["response"])
    call["arguments"]["bogus"] = 1
    assert not checks.verify_one(dict(tool, response=json.dumps(call))).ok
    ag = _draft("agentic.fs_calc", 0)
    assert not checks.verify_one(dict(ag, response=ag["response"].replace("Observation: ok", "Observation: done", 1)
                                      if "Observation: ok" in ag["response"] else ag["response"] + "\nAction: {\"tool\": \"rm\", \"args\": {}}")).ok


def test_langid():
    assert detect("El costo es de cinco dólares y el cambio es al final") == "es"
    assert detect("Der Preis ist hoch und das Wechselgeld ist am Ende klein") == "de"
    assert detect("总价是多少元") == "zh" and detect("Стоимость покупки") == "ru"
    ml = _draft("multilingual.word_problem", 5)
    assert detect(ml["prompt"]) == ml["spec"]["lang"]


def test_stoich_balance_and_safe_eval():
    assert checks.balance(["C3H8", "O2"], ["CO2", "H2O"]) == [1, 5, 3, 4]
    assert checks.safe_eval("(3*4+2)/7") == 2
    with pytest.raises(ValueError):
        checks.safe_eval("__import__('os')")


def test_lsh_math_and_dedupe():
    assert candidate_prob(0.9, 32, 4) > 0.999 and candidate_prob(0.3, 32, 4) < 0.25
    b, r = optimal_params(0.8, 128)
    assert b * r == 128
    lsh = MinHashLSH(128, 32)
    base = "the quick brown fox jumps over the lazy dog near the quiet river bank at dawn every single day of the year"
    texts = [base, base.replace("dawn", "dusk"), "an entirely different sentence about compilers and parsing tables today"]
    sig = np.stack([lsh.signature(t) for t in texts])
    keep, st = global_dedupe(sig, lsh.band_keys(sig), 0.55)  # true Jaccard of the edited pair = 13/19 = 0.68
    assert keep.tolist() == [True, False, True] and st["removed"] == 1
    idx = LSHIndex(lsh).build(["a", "b", "c"], sig)
    assert idx.query(lsh.signature(base + " ok"), 0.7) == "a"


def test_contamination_detectors(tmp_path):
    bench = tmp_path / "bench.jsonl"
    item = "A train leaves the station at noon traveling at sixty miles per hour toward a distant city on the coast"
    bench.write_text(json.dumps({"question": item}) + "\n")
    bi = BenchmarkIndex()
    assert bi.add_jsonl(bench, "toy") == 1
    assert bi.check("Prefix words. " + item + " and more").method == "exact_substring"
    w = item.split()
    para = " ".join(w[:9] + ["quickly"] + w[9:]) + " extra"            # one insertion: no exact substring
    assert bi.check(para).method in ("ngram13", "fuzzy_containment")
    spaced = " ".join(x + (" really" if i % 9 == 8 else "") for i, x in enumerate(w))   # insert every 9 words: no 13-gram survives
    hit = bi.check(spaced)
    assert hit is not None and hit.method == "fuzzy_containment"
    assert bi.check("Compute the gcd of 12 and 18 using the Euclidean algorithm step by step please") is None


def test_sources_fail_closed():
    reg = SourceRegistry()
    assert reg.check("synthetic:vincent-generators", "MIT").allowed
    assert not reg.check("crawl:unknown").allowed
    reg.register("forum", "CC-BY-SA-4.0")
    assert not reg.check("forum").allowed
    reg.register("teacher-out", "Apache-2.0")
    assert not reg.check("teacher-out", teacher="meta-llama/Llama-3.3-70B-Instruct").allowed


def test_shard_assignment():
    for n, s in ((100, 7), (1000, 8), (5, 5)):
        covered = [i for k in range(s) for i in range(*shard_range(k, n, s))]
        assert covered == list(range(n))
        assert all(lo <= i < hi for i in range(n) for lo, hi in [shard_range(shard_of(i, n, s), n, s)])


def _cfg(out, **kw):
    gens = ["math.word_problem", "logic.sudoku4", "instruction.multi_constraint", "tool_use.function_call", "code.synthesis"]
    return FactoryConfig(**{"name": "t", "out_dir": str(out), "n_records": 300, "n_shards": 3, "workers": 1,
                            "generators": gens, "checkpoint_every": 40, **kw})


def test_factory_resume_workers_and_versioning(tmp_path):
    m1, info = build(_cfg(tmp_path / "a"))
    assert verify_manifest(tmp_path / "a", m1) == [] and m1.stats["final_records"] > 200
    rows = [json.loads(l) for s in m1.shards for l in (tmp_path / "a" / s["file"]).read_text().splitlines()]
    assert all(validate(r) == [] for r in rows)
    assert rows[0]["provenance"]["transforms"][:3] == ["generate@1.0.0", "license@1.0.0", "verify@1.0.0"]
    # crash after 80 inputs per shard, resume with 2 workers: identical dataset hash
    run_shards(_cfg(tmp_path / "b", stop_after=80))
    m2, _ = build(_cfg(tmp_path / "b", workers=2))
    assert m2.dataset_hash == m1.dataset_hash
    # v2 with more records: diff + semver
    m3, _ = build(_cfg(tmp_path / "c", n_records=400, version="1.1.0"))
    d = diff(tmp_path / "a", m1, tmp_path / "c", m3)
    assert d["records_added"] > 0 and next_version(m1.version, d) == "1.1.0"
    m1.extra["x"] = 1
    m1.save(tmp_path / "m.json")
    assert Manifest.load(tmp_path / "m.json").dataset_hash == m1.dataset_hash
