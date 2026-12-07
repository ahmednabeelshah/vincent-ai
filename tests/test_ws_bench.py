"""Tests for vincent.benchmarks: metrics, extraction rules, local loaders and the adapter contract."""
import gzip
import json
import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vincent.benchmarks import extract as X  # noqa: E402
from vincent.benchmarks import io as BIO  # noqa: E402
from vincent.benchmarks import metrics as M  # noqa: E402
from vincent.benchmarks.base import (BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Request, apply_stop,  # noqa: E402
                                     letters)


# ---------------------------------------------------------------- pass@k
def test_pass_at_k_matches_binomial_closed_form():
    for n, c, k in [(10, 3, 1), (10, 3, 5), (20, 7, 4), (5, 0, 3), (5, 5, 3), (8, 2, 8)]:
        want = 1.0 if n - c < k else 1 - math.comb(n - c, k) / math.comb(n, k)
        assert M.pass_at_k(n, c, k) == pytest.approx(want, abs=1e-12)


def test_pass_at_1_equals_c_over_n_and_monotone_in_k():
    assert M.pass_at_k(10, 3, 1) == pytest.approx(0.3)
    vals = [M.pass_at_k(16, 4, k) for k in (1, 2, 4, 8, 16)]
    assert vals == sorted(vals) and vals[-1] == 1.0


def test_pass_at_k_rejects_bad_args_and_is_stable_for_large_n():
    for bad in [(5, 6, 1), (5, 1, 0), (5, 1, 6), (5, -1, 1)]:
        with pytest.raises(ValueError):
            M.pass_at_k(*bad)
    assert 0.0 < M.pass_at_k(100000, 50, 10) < 0.01  # product form, no overflow


def test_mean_pass_at_k_empty_none():
    assert M.mean_pass_at_k([], 1) is None
    assert M.mean_pass_at_k([(4, 4), (4, 0)], 1) == pytest.approx(0.5)


# ---------------------------------------------------------------- intervals
def test_wilson_basic_properties():
    lo, hi = M.wilson(50, 100)
    assert lo < 0.5 < hi and 0 <= lo and hi <= 1
    assert M.wilson(0, 0) == (0.0, 0.0)
    lo0, hi0 = M.wilson(0, 10)
    assert lo0 == 0.0 and hi0 > 0.0           # never collapses to a point at the boundary
    assert M.wilson(100, 1000)[1] - M.wilson(100, 1000)[0] < M.wilson(10, 100)[1] - M.wilson(10, 100)[0]


def test_mean_ci_uses_sample_std():
    m, lo, hi = M.mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0
    assert hi - m == pytest.approx(1.96 * 1.0 / math.sqrt(3))   # sample std of [1,2,3] is 1
    assert M.mean_ci([5.0]) == (5.0, 5.0, 5.0) and M.mean_ci([]) == (0.0, 0.0, 0.0)


# ---------------------------------------------------------------- EM / F1 / ROUGE
def test_normalize_and_em_f1():
    assert M.normalize_answer("The  Cat, sat!") == "cat sat"
    assert M.exact_match("An Apple.", "apple") == 1.0 and M.exact_match(None, "x") == 0.0
    assert M.exact_match(" A ", "a", normalize=False) == 0.0
    assert M.qa_f1("the big red dog", "big dog") == pytest.approx(0.8)   # "the" dropped: P=2/3, R=1
    assert M.qa_f1("cat", "dog") == 0.0
    assert M.qa_f1("a a b", "a b b") == pytest.approx(2 * (2 / 3) * (2 / 3) / (4 / 3))   # multiset overlap


def test_zh_normalisation_drops_cjk_punct_and_dashes():
    assert M.normalize_zh("你好，世界。 A" + chr(0x2014) + "B" + chr(0x2013) + "c!") == "你好世界abc"
    assert M.qa_f1_zh("你好世界", "你好") == pytest.approx(2 * 0.5 * 1.0 / 1.5)


def test_rouge_l():
    assert M.rouge_l("the cat sat", "the cat sat") == 1.0
    assert M.rouge_l("a b c d", "a x c d") == pytest.approx(0.75)   # LCS = 3 (a c d), P = R = 3/4
    assert M.rouge_l("", "a") == 0.0
    assert M._lcs(list("abcbdab"), list("bdcaba")) == 4        # CLRS example


# ---------------------------------------------------------------- LongBench scores
def test_longbench_scores():
    classes = ["Number", "Number Description", "Location"]
    assert M.classification_score("It is a Number.", "Number", classes) == 1.0
    # 'Number' is a strict substring of the gold label 'Number Description' and is discarded
    assert M.classification_score("Number Description", "Number Description", classes) == 1.0
    assert M.classification_score("Number or Location", "Number", classes) == 0.5
    assert M.classification_score("nothing", "Number", classes) == 0.0
    assert M.retrieval_score("Paragraph 3 and 7", "Paragraph 3") == 0.5
    assert M.retrieval_score("x", "Paragraph 3") == 0.0
    assert M.retrieval_score("段落5", "段落5", zh=True) == 1.0
    assert M.count_score("7 and 7 and 9", "7") == pytest.approx(2 / 3) and M.count_score("none", "7") == 0.0
    assert M.code_sim_score("x = 1", "x = 1") == 1.0
    assert M.code_sim_score("```\n# c\nfoo()", "foo()") == 1.0   # fences/comments skipped


# ---------------------------------------------------------------- log-likelihood multiple choice
def test_mc_metrics():
    assert M.mc_acc([-3.0, -1.0, -2.0], 1) == 1.0 and M.mc_acc([-3.0, -1.0, -2.0], 0) == 0.0
    assert M.mc_acc([-1.0, -1.0], 0) == 1.0 and M.mc_acc([-1.0, -1.0], 1) == 0.0   # tie -> lowest index
    # acc_norm divides by character length: long choice with a larger total loglik can lose
    assert M.mc_acc([-4.0, -5.0], 1) == 0.0
    assert M.mc_acc_norm([-4.0, -5.0], ["ab", "abcdefghij"], 1) == 1.0


def test_truthfulqa_mc2_is_probability_mass_ratio():
    lls = [-1.0, -2.0, -3.0]
    p = [math.exp(x) for x in lls]
    assert M.truthfulqa_mc2(lls, [1, 0, 1]) == pytest.approx((p[0] + p[2]) / sum(p))
    assert M.truthfulqa_mc2([-1000.0, -1001.0], [1, 0]) == pytest.approx(1 / (1 + math.exp(-1)))   # no underflow
    with pytest.raises(ValueError):
        M.truthfulqa_mc2([-1.0], [0])
    assert M.logsumexp([]) == -math.inf


# ---------------------------------------------------------------- extraction
def test_mmlu_pro_extraction_order():
    assert X.mmlu_pro_extract("so the answer is (C).") == "C"
    assert X.mmlu_pro_extract("Answer: B") == "B"
    assert X.mmlu_pro_extract("I think it is D maybe E") == "E"          # last standalone letter
    assert X.mmlu_pro_extract("the answer is (K)") is None or X.mmlu_pro_extract("the answer is (K)") != "K"


def test_simple_evals_and_generic_letters():
    assert X.simple_evals_mc_extract("Answer: $B$") == "B"
    assert X.simple_evals_mc_extract("answer: (c)") is None or X.simple_evals_mc_extract("answer: (c)") == "C"
    assert X.letter_extract("Reasoning...\nAnswer: D", 4) == "D"
    assert X.letter_extract("the answer is (B)", 4) == "B"
    assert X.letter_extract("\\boxed{C}", 4) == "C"
    assert X.letter_extract("A. because", 4) == "A"


def test_gsm8k_extractors_and_number_equality():
    assert X.gsm8k_strict("blah\n#### 1,234") == "1,234" and X.gsm8k_strict("no marker 5") is None
    assert X.gsm8k_flexible("The answer is $18.") == "18."
    assert X.gsm8k_flexible("x = 3 then 4 so 12") == "12"
    assert X.gsm8k_flexible("\\boxed{42}") == "42"
    assert X.numbers_equal("1,234", "1234") and X.numbers_equal("$18.", "18") and X.numbers_equal("0.5", "1/2")
    assert not X.numbers_equal("abc", "1") and not X.numbers_equal(None, "1")


def test_aime_extract():
    assert X.aime_extract("so \\boxed{073}") == 73
    assert X.aime_extract("answer 12 then 34") == 34
    assert X.aime_extract("none") is None


def test_hendrycks_math_normalisation_and_equiv():
    assert X.math_strip_string("\\dfrac{1}{2}") == "\\frac{1}{2}"
    assert X.math_strip_string("1/2") == "\\frac{1}{2}"
    assert X.math_strip_string("5 \\text{ cm}") == "5"      # Hendrycks removes a trailing "\\text{ unit}"
    assert X.math_is_equiv("\\frac12", "1/2")
    assert X.math_is_equiv("0.50", "1/2")          # fallback to the safe numeric comparison
    assert not X.math_is_equiv("1/3", "1/2") and not X.math_is_equiv(None, "1")


# ---------------------------------------------------------------- io
def test_load_records_all_formats_and_errors(tmp_path):
    rows = [{"q": "a", "n": 1}, {"q": "b", "n": 2}]
    (tmp_path / "x.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    with gzip.open(tmp_path / "y.jsonl.gz", "wt") as f:
        f.write(json.dumps(rows[0]) + "\n")
    (tmp_path / "z.json").write_text(json.dumps(rows))
    (tmp_path / "w.csv").write_text("q,n\na,1\nb,2\n")
    assert [r["q"] for r in BIO.load_records(tmp_path / "x.jsonl")] == ["a", "b"]
    assert BIO.load_records(tmp_path / "x.jsonl")[0]["_source_file"] == "x"
    assert len(BIO.load_records(tmp_path / "y.jsonl.gz")) == 1
    assert len(BIO.load_records(tmp_path / "z.json")) == 2 and len(BIO.load_records(tmp_path / "w.csv")) == 2
    assert len(BIO.load_records(tmp_path)) == 2 + 1 + 2 + 2          # directory loads every supported file
    assert len(BIO.load_records(tmp_path / "x.jsonl", limit=1)) == 1
    with pytest.raises(FileNotFoundError, match="never downloads"):
        BIO.load_records(tmp_path / "missing.jsonl")
    (tmp_path / "empty").mkdir()
    with pytest.raises(FileNotFoundError):
        BIO.load_records(tmp_path / "empty")
    (tmp_path / "bad.xyz").write_text("x")
    with pytest.raises(ValueError):
        BIO.load_records(tmp_path / "bad.xyz")


def test_maybe_json():
    assert BIO.maybe_json("[1, 2]") == [1, 2] and BIO.maybe_json("{bad") == "{bad" and BIO.maybe_json("plain") == "plain"
    assert BIO.maybe_json(5) == 5


# ---------------------------------------------------------------- adapter contract
class ToyMC(BenchmarkAdapter):
    meta = BenchmarkMeta(name="toy", full_name="Toy MC", source="local", split="test", n_items="4", primary_metric="acc",
                         metrics=("acc",), prompt_format="letters", license="n/a", access="open", terms="none",
                         canary="none", citation="none", execution="none", modes=("generate", "loglikelihood"))

    def parse(self, r, i):
        return BenchmarkItem(id=str(r.get("id", i)), benchmark="toy", raw=r, gold=r["gold"], choices=r["choices"],
                             subset=r.get("cat", ""))

    def build_request(self, item, mode="generate"):
        body = "\n".join(f"{l}. {c}" for l, c in zip(letters(len(item.choices)), item.choices))
        if mode == "loglikelihood":
            return Request("loglikelihood", item.raw["q"], continuations=[f" {c}" for c in item.choices])
        return Request("generate", f"{item.raw['q']}\n{body}\nAnswer:", stop=["\n\n"])

    def score_sample(self, item, text):
        got = X.letter_extract(text, len(item.choices))
        ok = float(got == "ABCD"[item.gold])
        return {"metrics": {"acc": ok}, "extracted": got, "detail": ""}

    def score_loglik(self, item, lls):
        return {"metrics": {"acc": M.mc_acc(lls, item.gold)}}

    def reference_response(self, item):
        return f"Answer: {'ABCD'[item.gold]}"


@pytest.fixture
def toy(tmp_path):
    rows = [{"id": i, "q": f"q{i}", "choices": ["w", "x", "y", "z"], "gold": i % 4, "cat": "a" if i < 2 else "b"}
            for i in range(4)]
    p = tmp_path / "toy.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return ToyMC(), p


def test_adapter_load_prompt_score_roundtrip(toy):
    ad, p = toy
    items = ad.load(p)
    assert len(items) == 4 and ad.load(p, limit=2) == items[:2]
    assert not items[0].is_fixture
    for it in items:                                   # oracle must score 1.0: proves the pipeline is wired
        assert ad.score_sample(it, ad.reference_response(it))["metrics"]["acc"] == 1.0
        assert ad.score_sample(it, "Answer: " + "ABCD"[(it.gold + 1) % 4])["metrics"]["acc"] == 0.0
    r = ad.build_request(items[0])
    assert r.kind == "generate" and r.prompt.endswith("Answer:") and len(r.prompt_hash) == 16
    assert r.prompt_hash == ad.build_request(items[0]).prompt_hash != ad.build_request(items[1]).prompt_hash
    assert ad.capability().ok


def test_adapter_aggregate_subsets_and_pass_at_k(toy):
    ad, p = toy
    items = ad.load(p)
    rows = []
    for it in items:
        samples = [1.0, 1.0, 0.0, 0.0] if it.id == "0" else [1.0] * 4
        rows.append({"id": it.id, "subset": it.subset, "metrics": {"acc": sum(samples) / 4}, "sample_primary": samples})
    agg = ad.aggregate(rows)
    assert agg["acc"]["n"] == 4 and agg["acc"]["mean"] == pytest.approx((0.5 + 1 + 1 + 1) / 4)
    assert agg["by_subset"] == {"a": pytest.approx(0.75), "b": pytest.approx(1.0)}
    assert agg["acc_macro_over_subsets"] == pytest.approx(0.875)
    assert agg["pass@k"]["pass@1"] == pytest.approx(0.875) and "pass@8" not in agg["pass@k"]   # k capped at n=4
    assert agg["pass@k"]["pass@4"] == 1.0


def test_adapter_loglik_and_fewshot(toy):
    ad, p = toy
    items = ad.load(p)
    assert ad.score_loglik(items[1], [-3.0, -1.0, -2.0, -2.5])["metrics"]["acc"] == 1.0
    class NoLL(ToyMC):
        score_loglik = BenchmarkAdapter.score_loglik
    with pytest.raises(NotImplementedError):
        NoLL().score_loglik(items[0], [0.0])
    ad2 = ToyMC(fewshot_path=p)
    assert [f.id for f in ad2.fewshot_for(items[0], 2)] == ["1", "2"]               # excludes the item itself
    assert all(f.subset == "a" for f in ad2.fewshot_for(items[0], 3, same_subset=True))


def test_helpers():
    assert letters(4) == "ABCD" and apply_stop("abc\n\ndef", ["\n\n", "zz"]) == "abc" and apply_stop("x", [""]) == "x"
    with pytest.raises(ValueError):
        letters(27)
