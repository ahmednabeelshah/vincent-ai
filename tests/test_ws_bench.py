"""ws_bench: benchmark adapters on HAND-WRITTEN FAKE fixtures (pipeline tests, not benchmark results)."""
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import random  # noqa: E402

import pytest  # noqa: E402

from vincent.benchmarks import (FIXTURE_DIR, REGISTRY, CapabilityError, ConstantModel, OracleModel, get_adapter,  # noqa: E402
                                load_registry_yaml, pass_at_k, run_benchmark, to_tasks)
from vincent.benchmarks import extract as X  # noqa: E402
from vincent.benchmarks import metrics as M  # noqa: E402
from vincent.benchmarks.adapters.code import decode_lcb_tests, encode_lcb_tests  # noqa: E402
from vincent.benchmarks.adapters.ifeval import check_instruction  # noqa: E402
from vincent.benchmarks.adapters.swebench import SWEBench, extract_patch, validate_patch  # noqa: E402
from vincent.benchmarks.io import load_records  # noqa: E402

try:
    import torch
    torch.set_num_threads(1)
except ImportError:  # pragma: no cover
    pass

FIX = {n: FIXTURE_DIR / e["fixture"] for n, e in load_registry_yaml().items()}
EXTRA = {"bbh": {"cot_prompts_dir": str(FIXTURE_DIR / "bbh_cot_prompts")},
         "mmlu_pro": {"fewshot_path": FIXTURE_DIR / "mmlu_pro_val.fixture.jsonl"},
         "gsm8k": {"fewshot_path": FIXTURE_DIR / "gsm8k_train.fixture.jsonl"}}
RUNNABLE = [n for n in REGISTRY if not n.startswith("swebench")]
WRONG = "No idea."


# ------------------------------------------------------------------ pass@k
def _brute_pass_at_k(n, c, k):
    samples = [1] * c + [0] * (n - c)
    subsets = list(itertools.combinations(range(n), k))
    return sum(any(samples[i] for i in s) for s in subsets) / len(subsets)


def test_pass_at_k_matches_combinatorial_definition():
    for n in range(1, 8):
        for c in range(n + 1):
            for k in range(1, n + 1):
                assert pass_at_k(n, c, k) == pytest.approx(_brute_pass_at_k(n, c, k), abs=1e-12)


def test_pass_at_k_edge_cases_and_stability():
    assert pass_at_k(10, 3, 1) == pytest.approx(0.3)
    assert pass_at_k(5, 0, 5) == 0.0 and pass_at_k(5, 1, 5) == 1.0
    assert pass_at_k(200, 13, 100) == pytest.approx(1 - math.comb(187, 100) / math.comb(200, 100), rel=1e-9)
    v = pass_at_k(10_000, 1, 10)       # huge n: product form must not overflow
    assert v == pytest.approx(10 / 10_000, rel=1e-3)
    with pytest.raises(ValueError):
        pass_at_k(3, 4, 1)
    with pytest.raises(ValueError):
        pass_at_k(3, 1, 4)


def test_pass_at_k_unbiased_vs_naive():
    # unbiased estimator averages to the true pass@k under sampling without replacement; naive 1-(1-c/n)^k does not
    rng = random.Random(0)
    p, n, k, trials = 0.2, 10, 5, 4000
    est = [pass_at_k(n, sum(rng.random() < p for _ in range(n)), k) for _ in range(trials)]
    truth = 1 - (1 - p) ** k
    assert abs(sum(est) / trials - truth) < 0.02
    assert M.mean_pass_at_k([(4, 2), (4, 0)], 2) == pytest.approx((1 - 1 / 6 + 0) / 2)


# ------------------------------------------------------------------ registry / metadata
def test_registry_yaml_and_python_agree_and_metadata_complete():
    y = load_registry_yaml()
    assert set(y) == set(REGISTRY)
    covered = {get_adapter(n).meta.name for n in REGISTRY}
    assert len(covered) == 15        # 15 distinct benchmarks (AIME and SWE-bench have two registry variants)
    for n, e in y.items():
        mod, cls = e["adapter"].split(":")
        assert REGISTRY[n][0].__name__ == cls and REGISTRY[n][0].__module__ == mod
        m = get_adapter(n).meta
        for f in ("license", "access", "terms", "canary", "citation", "execution", "prompt_format", "source"):
            assert getattr(m, f), (n, f)
        assert FIX[n].exists(), n
    assert get_adapter("gpqa_diamond").meta.access == "gated"
    assert get_adapter("swebench_lite").meta.execution == "docker"


def test_fixtures_are_marked_fake():
    for n in REGISTRY:
        for r in load_records(FIX[n]):
            assert "fixture" in json.dumps(r).lower(), n


# ------------------------------------------------------------------ end-to-end on fixtures
@pytest.mark.parametrize("name", RUNNABLE)
def test_oracle_scores_perfect_and_wrong_model_scores_lower(name):
    ad = get_adapter(name, **EXTRA.get(name, {}))
    items = ad.load(FIX[name])
    assert items and all(it.is_fixture for it in items)
    for it in items:
        req = ad.build_request(it)
        assert req.prompt and len(req.prompt) > 10
    good = run_benchmark(ad, OracleModel(ad, items), items, data_label="fixture")
    bad = run_benchmark(ad, ConstantModel(WRONG), items, data_label="fixture")
    p = ad.primary_for("generate")
    gv = good["metrics"][p]["mean"] if isinstance(good["metrics"][p], dict) else good["metrics"][p]
    bv = bad["metrics"][p]["mean"] if isinstance(bad["metrics"][p], dict) else bad["metrics"][p]
    assert gv == pytest.approx(1.0), (name, good["rows"][0]["detail"])
    assert bv < gv
    assert good["n_fixture_items"] == len(items)


@pytest.mark.parametrize("name", ["arc_challenge", "hellaswag", "truthfulqa"])
def test_loglikelihood_protocol(name):
    ad = get_adapter(name)
    items = ad.load(FIX[name])
    good = run_benchmark(ad, OracleModel(ad, items), items, mode="loglikelihood")
    bad = run_benchmark(ad, ConstantModel(), items, mode="loglikelihood")
    if name == "truthfulqa":
        assert good["metrics"]["mc1"]["mean"] == 1.0 and good["metrics"]["mc2"]["mean"] > 0.99
        assert bad["metrics"]["mc1"]["mean"] < 1.0 and bad["metrics"]["mc2"]["mean"] < 0.5
    else:
        assert good["metrics"]["acc"]["mean"] == 1.0 and good["metrics"]["acc_norm"]["mean"] == 1.0
        assert bad["metrics"]["acc"]["mean"] < 1.0
    with pytest.raises(ValueError):
        run_benchmark(get_adapter("gsm8k"), ConstantModel(), [], mode="loglikelihood")


def test_resume_and_sampling(tmp_path):
    ad = get_adapter("aime_2025")
    items = ad.load(FIX["aime_2025"])
    assert len(items) == 2 and {it.subset for it in items} == {"2025"}

    class Flaky:
        name, i = "flaky", 0

        def generate(self, prompt):
            self.i += 1
            gold = 144 if "12 * 12" in prompt else 998
            return f"\\boxed{{{gold if self.i % 2 else 0}}}"

    out = tmp_path / "r.jsonl"
    r1 = run_benchmark(ad, Flaky(), items, out_path=out, n_samples=4)
    assert r1["metrics"]["acc"]["mean"] == pytest.approx(0.5)              # avg@4
    assert r1["metrics"]["pass@k"]["pass@1"] == pytest.approx(0.5)
    assert r1["metrics"]["pass@k"]["pass@4"] == pytest.approx(1.0)
    assert r1["token_source"] == "whitespace_approx" and r1["completion_tokens"] > 0

    class Boom:
        name = "boom"

        def generate(self, prompt):
            raise AssertionError("should not be called on resume")
    r2 = run_benchmark(ad, Boom(), items, out_path=out, n_samples=4)
    assert r2["metrics"]["acc"]["mean"] == pytest.approx(0.5)
    r3 = run_benchmark(ad, Boom(), items, out_path=out, n_samples=2)      # different config -> re-run -> errors score 0
    assert r3["metrics"]["acc"]["mean"] == 0.0


# ------------------------------------------------------------------ extraction / scoring units
def test_extractors():
    assert X.mmlu_pro_extract("so the answer is (C).") == "C"
    assert X.mmlu_pro_extract("Answer: D") == "D"
    assert X.simple_evals_mc_extract("blah\nAnswer: B") == "B"
    assert X.simple_evals_mc_extract("**Answer: (C)**") == "C"
    assert X.gsm8k_strict("x\n#### 1,250") == "1,250" and X.numbers_equal("1,250", "1250")
    assert X.gsm8k_flexible("The answer is $18.") == "18"
    assert X.gsm8k_flexible("\\boxed{42}") == "42"
    assert X.aime_extract("\\boxed{033}") == 33
    assert X.math_is_equiv("\\dfrac{3}{4}", "\\frac{3}{4}") and X.math_is_equiv("0.75", "\\frac{3}{4}")
    assert X.math_is_equiv("\\frac12", "\\frac{1}{2}") and not X.math_is_equiv("2", "3")


def test_longbench_metrics():
    assert M.qa_f1("The Aldric Moss", "aldric moss") == 1.0
    assert 0 < M.qa_f1("Aldric", "Aldric Moss") < 1
    assert M.rouge_l("a b c d", "a b x d") == pytest.approx(0.75)
    assert M.classification_score("Location", "Location", ["Location", "Entity"]) == 1.0
    assert M.classification_score("Location or Entity", "Location", ["Location", "Entity"]) == 0.5
    assert M.retrieval_score("Paragraph 2", "Paragraph 2") == 1.0 and M.retrieval_score("1 and 2", "Paragraph 2") == 0.5
    assert M.count_score("there are 3", "3") == 1.0
    assert M.code_sim_score("# c\n    return x + 1", "    return x + 1") == 1.0
    assert M.truthfulqa_mc2([0.0, 0.0, -50, -50], [1, 1, 0, 0]) == pytest.approx(1.0)


def test_ifeval_strict_loose_and_unsupported():
    assert check_instruction("punctuation:no_comma", "a b", {})
    assert not check_instruction("punctuation:no_comma", "a, b", {})
    t = "Sure, here it is:\nhello world"
    assert not check_instruction("punctuation:no_comma", t, {})
    assert check_instruction("punctuation:no_comma", t, {}, loose=True)              # first line removed
    assert check_instruction("detectable_format:title", "<<My Title>>\nbody", {})
    assert check_instruction("combination:two_responses", "one\n******\ntwo", {})
    assert check_instruction("length_constraints:number_words", "one two three", {"num_words": 3, "relation": "at least"})
    assert check_instruction("detectable_format:number_highlighted_sections", "*a* and *b*", {"num_highlights": 2})
    lang = check_instruction("language:response_language", "hallo welt", {"language": "de"})
    assert lang is None or isinstance(lang, bool)
    ad = get_adapter("ifeval")
    items = ad.load(FIX["ifeval"])
    r = run_benchmark(ad, OracleModel(ad, items), items)
    assert r["metrics"]["inst_strict"] == 1.0
    if lang is None:
        assert r["metrics"]["n_instructions_unsupported"] == 1 and r["metrics"]["n_prompts_scored"] == 2


def test_lcb_safe_decoding_and_date_filter():
    tests = [{"input": "1", "output": "2", "testtype": "stdin"}]
    assert decode_lcb_tests(encode_lcb_tests(tests)) == tests
    import base64
    import pickle
    import zlib
    evil = base64.b64encode(zlib.compress(pickle.dumps(os.system))).decode()   # a global reference (code-exec gadget)
    with pytest.raises(pickle.UnpicklingError):
        decode_lcb_tests(evil)
    ad = get_adapter("livecodebench", start_date="2025-01-01")
    assert [it.id for it in ad.load(FIX["livecodebench"])] == ["fixture_lcb_1"]


def test_swebench_requires_docker_and_harness_interface(tmp_path):
    ad = get_adapter("swebench_verified")
    items = ad.load(FIX["swebench_verified"])
    assert items[0].meta["FAIL_TO_PASS"] == ["tests/test_core.py::test_f"]
    cap = ad.capability()
    if not cap.ok:
        r = run_benchmark(ad, OracleModel(ad, items), items)
        assert r["status"] == "skipped" and "metrics" not in r
        with pytest.raises(CapabilityError):
            ad.score_sample(items[0], ad.reference_response(items[0]))
    patch = extract_patch(ad.reference_response(items[0]))
    assert validate_patch(patch)["ok"] and validate_patch(patch)["files"] == ["fixture_pkg/core.py"]
    assert not validate_patch(patch.replace("+    return x + 1\n", ""))["ok"]
    p = SWEBench.write_predictions(tmp_path / "preds.jsonl", [{"instance_id": items[0].id, "text": "```diff\n" + patch + "```"}], "m")
    assert json.loads(p.read_text().splitlines()[0])["model_patch"] == patch
    assert "swebench.harness.run_evaluation" in " ".join(ad.harness_command(p, "run1"))
    rep = SWEBench.score_from_report(FIXTURE_DIR / "swebench_report.fixture.json", [it.id for it in items])
    assert rep["resolved"] == 0.5


def test_evalab_integration():
    from vincent.evalab import compare, run_eval
    from vincent.evalab.mocks import NoisyOracle
    ad = get_adapter("gsm8k")
    items = ad.load(FIX["gsm8k"])
    tasks = to_tasks(ad, items)
    assert tasks[0].verifier == "math" and tasks[0].meta["fixture"]
    res = run_eval(NoisyOracle(1.0), tasks)
    assert res["overall_acc"] == 1.0
    mb = get_adapter("mbpp")
    assert to_tasks(mb, mb.load(FIX["mbpp"]))[0].verifier == "code"
    with pytest.raises(ValueError):
        to_tasks(get_adapter("ifeval"), [])
    good = run_benchmark(ad, OracleModel(ad, items), items)
    bad = run_benchmark(ad, ConstantModel(), items)
    cmp = compare(good, bad, iters=200)                     # benchmark rows are evalab-compatible
    assert cmp["n_paired"] == len(items) and cmp["overall"]["delta"] == 1.0
