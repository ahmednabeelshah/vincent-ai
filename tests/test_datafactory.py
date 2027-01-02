import json

from vincent.datafactory import Decontaminator, Deduper, process
from vincent.datafactory import synth
from vincent.datafactory.scoring import DifficultyModel, difficulty_bin, empirical_difficulty, quality_score
from vincent.evalab import build_suite


def test_dedupe_exact_and_near():
    d = Deduper()
    base = "Write a python function that returns the sum of squares of a list of integers and handles empty lists gracefully"
    assert d.check_and_add("a", base) is None
    assert d.check_and_add("b", base.upper() + "!!") == "a"                     # exact after normalization
    assert d.check_and_add("c", base.replace("gracefully", "correctly")) == "a"   # near duplicate
    assert d.check_and_add("d", "Compute the remainder of 77 divided by 5 in base ten please now") is None


def test_decontamination_blocks_eval_overlap():
    suite = build_suite(10, domains=["math", "factual"])
    dc = Decontaminator(8)
    dc.add_tasks(suite)
    assert dc.contaminated(suite[0].prompt + " extra words")
    assert not dc.contaminated("Write a haiku about distributed consensus protocols in rust")
    assert dc.overlap_report([t.prompt for t in suite])["rate"] == 1.0


def test_synth_is_all_verifiable():
    recs = list(synth.generate(120, langs=["en", "ur", "zh", "es"]))
    assert {r["domain"] for r in recs} == {"math", "logic", "code", "instruction", "decomposition"}
    assert {r["lang"] for r in recs} >= {"en", "ur", "zh"}


def test_pipeline_verified_only_dedupe_resume(tmp_path):
    recs = list(synth.generate(150))
    bad = dict(recs[0], id="bad", prompt="unique prompt about nothing at all to avoid dedupe 12345", response="Final answer: \\boxed{-999}")
    stream = recs + [bad, dict(recs[3], id="dupe")]
    s = process(iter(stream), tmp_path / "a")
    assert s["rej_unverified"] >= 1 and s["rej_duplicate"] >= 1 and s["accepted"] > 50
    rows = [json.loads(l) for l in (tmp_path / "a/accepted.jsonl").read_text().splitlines()]
    assert all(r["id"] != "bad" for r in rows)
    # interrupt at 60, resume, must equal the uninterrupted run
    process(iter(stream), tmp_path / "b", max_records=60)
    process(iter(stream), tmp_path / "b")
    assert (tmp_path / "b/accepted.jsonl").read_text() == (tmp_path / "a/accepted.jsonl").read_text()


def test_pipeline_decontaminates(tmp_path):
    suite = build_suite(30, domains=["math", "logic", "code"])
    dc = Decontaminator(8)
    dc.add_tasks(suite)
    recs = list(synth.generate(300))
    s = process(iter(recs), tmp_path / "c", decon=dc)
    kept = [json.loads(l)["prompt"] for l in (tmp_path / "c/accepted.jsonl").read_text().splitlines()]
    assert dc.overlap_report(kept)["contaminated"] == 0
    assert s["accepted"] > 0


def test_scoring():
    assert quality_score("q", "garbage", verified=False) == 0.0
    assert quality_score("What is 2+2?", "2+2=4. Final answer: 4", True) > 0.8
    assert quality_score("q", "a b c " * 200 + "final answer: 1", True) < quality_score("q", "Step 1: add. Therefore the answer is 4.", True)
    assert difficulty_bin(empirical_difficulty(0, 8)) == 5 and difficulty_bin(empirical_difficulty(8, 8)) == 1
    ps = ["Compute 2+2", "Prove that for all n the sum of the first n odd numbers equals n^2 given induction", "hi"]
    m = DifficultyModel().fit(ps, [0.1, 0.9, 0.0])
    assert m.predict(ps[1]) > m.predict(ps[0])
