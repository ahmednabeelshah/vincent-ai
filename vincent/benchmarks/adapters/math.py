"""Math benchmarks with exactly checkable final answers: GSM8K, MATH-500, AIME 2024/2025.

Metric: accuracy of the extracted final answer. With n>1 samples per problem (standard for AIME: e.g. 16-64 samples at
temperature 0.6 for reasoning models) the runner reports the mean per-problem accuracy (= unbiased pass@1, often
called avg@n) plus unbiased pass@k.
"""
from __future__ import annotations

import re
from typing import Any, Dict, Optional

from ...verifiers import extract_boxed
from .. import extract as X
from ..base import BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Request

BOXED_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."


class GSM8K(BenchmarkAdapter):
    meta = BenchmarkMeta(
        name="gsm8k", full_name="GSM8K", source="openai/gsm8k (main)", split="test", n_items="1319",
        primary_metric="flexible_match", metrics=("flexible_match", "strict_match"),
        prompt_format="lm-eval gsm8k: k-shot 'Question: {q}\\nAnswer: {worked solution ending in #### N}' from the train "
                      "split (5-shot default when a few-shot file is supplied); 0-shot otherwise with a boxed-answer instruction. "
                      "strict = '#### N' regex, flexible = boxed > 'the answer is' > #### > last number; numeric equality",
        license="MIT", access="open", terms="Free use with citation.",
        canary="none published", citation="Cobbe et al., 2021. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168.",
        execution="none")

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        gold = r["answer"].split("####")[-1].strip().replace(",", "")
        return BenchmarkItem(str(r.get("id", i)), self.meta.name, r, gold)

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        k = (5 if self.fewshot else 0) if self.n_shot is None else self.n_shot
        shots = self.fewshot_for(item, k)
        if shots:
            p = "".join(f"Question: {f.raw['question']}\nAnswer: {f.raw['answer']}\n\n" for f in shots)
            return Request("generate", p + f"Question: {item.raw['question']}\nAnswer:", stop=["Question:", "\n\n\n"],
                           max_new_tokens=512)
        return Request("generate", f"{item.raw['question']}\n{BOXED_INSTRUCTION}", max_new_tokens=2048)

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        strict, flex = X.gsm8k_strict(text), X.gsm8k_flexible(text)
        return {"metrics": {"flexible_match": float(X.numbers_equal(flex, item.gold)),
                            "strict_match": float(X.numbers_equal(strict, item.gold))},
                "extracted": flex, "detail": f"strict={strict} flex={flex} gold={item.gold}"}

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"Working omitted.\n#### {item.gold}"


class MATH500(BenchmarkAdapter):
    meta = BenchmarkMeta(
        name="math500", full_name="MATH-500", source="HuggingFaceH4/MATH-500", split="test", n_items="500",
        primary_metric="acc", metrics=("acc",),
        prompt_format="0-shot: '{problem}\\n<boxed instruction>' (Qwen/DeepSeek-R1 eval style); last \\boxed{} extracted; "
                      "Hendrycks is_equiv normalisation, then safe numeric/sympy equivalence",
        license="MIT (MATH dataset)", access="open",
        terms="Free use with citation (MATH: Hendrycks et al.; subset: Lightman et al.).",
        canary="none published; MATH test problems are widely leaked online - always run n-gram decontamination",
        citation="Hendrycks et al., 2021. Measuring Mathematical Problem Solving With the MATH Dataset. NeurIPS; "
                 "Lightman et al., 2023. Let's Verify Step by Step (500-problem subset).",
        execution="none")

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        return BenchmarkItem(str(r.get("unique_id", i)), self.meta.name, r, str(r["answer"]),
                             subset=str(r.get("subject", "")), meta={"level": r.get("level")})

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        return Request("generate", f"{item.raw['problem']}\n{BOXED_INSTRUCTION}", max_new_tokens=4096)

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        pred = extract_boxed(text)
        ok = X.math_is_equiv(pred, item.gold)
        return {"metrics": {"acc": float(ok)}, "extracted": pred, "detail": f"pred={pred} gold={item.gold}"}

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"Working omitted. The final answer is $\\boxed{{{item.gold}}}$."


class AIME(BenchmarkAdapter):
    meta = BenchmarkMeta(
        name="aime", full_name="AIME 2024 + 2025", source="Maxwell-Jia/AIME_2024; opencompass/AIME2025 (or yentinglin/aime_2025)",
        split="30 problems per year", n_items="30 per year (60 total)", primary_metric="acc", metrics=("acc",),
        prompt_format="0-shot: '{problem}\\n<boxed instruction>'; integer answer 0-999 from the last \\boxed{} (else last "
                      "integer); report avg@n over n>=16 samples (T=0.6) plus unbiased pass@k",
        license="Problems (c) Mathematical Association of America; HF mirrors are labelled MIT by their uploaders",
        access="open",
        terms="MAA owns the problems; use for evaluation with attribution, do not redistribute bulk copies.",
        canary="none published; AIME problems/solutions are public on AoPS - contamination risk is high, prefer the newest "
               "year that post-dates the model's training cutoff",
        citation="Mathematical Association of America, American Invitational Mathematics Examination 2024 and 2025.",
        execution="none")

    def __init__(self, *a: Any, years: Optional[tuple] = None, **kw: Any):
        self.years = tuple(str(y) for y in years) if years else None
        super().__init__(*a, **kw)

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        rid = str(r.get("ID") or r.get("id") or i)
        q = r.get("Problem") or r.get("problem") or r.get("question")
        ans = r.get("Answer", r.get("answer"))
        m = re.search(r"(20\d\d)", f"{r.get('year', '')} {rid} {r.get('_source_file', '')}")
        return BenchmarkItem(rid, self.meta.name, r, int(str(ans).strip()), subset=m.group(1) if m else "",
                             meta={"problem": q})

    def keep(self, item: BenchmarkItem) -> bool:
        return self.years is None or item.subset in self.years

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        return Request("generate", f"{item.meta['problem']}\n{BOXED_INSTRUCTION}", max_new_tokens=32768)

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        pred = X.aime_extract(text)
        return {"metrics": {"acc": float(pred == item.gold)}, "extracted": pred, "detail": f"pred={pred} gold={item.gold}"}

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"Working omitted. \\boxed{{{item.gold}}}"
