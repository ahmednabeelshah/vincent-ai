"""Multiple-choice knowledge/reasoning benchmarks: MMLU-Pro, GPQA Diamond, ARC-Challenge, HellaSwag, TruthfulQA.

Generative protocol: lettered options, CoT allowed, letter extracted with the reference harness's regex; metric =
accuracy (= exact match of the letter). Log-likelihood protocol (ARC, HellaSwag, TruthfulQA): lm-eval-harness
``acc``/``acc_norm`` (argmax of log p(choice | context), optionally length-normalised) and TruthfulQA MC1/MC2.
"""
from __future__ import annotations

import hashlib
import random
import re
from typing import Any, Dict, List, Optional

from .. import extract as X
from .. import metrics as M
from ..base import BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Request, letters


def _seeded_perm(key: str, n: int) -> List[int]:
    """Deterministic permutation keyed by item id (so a shuffled MC order is reproducible across runs)."""
    rng = random.Random(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
    p = list(range(n))
    rng.shuffle(p)
    return p


def _options(choices: List[str], sep: str = ". ") -> str:
    return "\n".join(f"{L}{sep}{c}" for L, c in zip(letters(len(choices)), choices))


class _MCBase(BenchmarkAdapter):
    """Shared generative scoring: gold is the correct choice index."""

    def extract(self, item: BenchmarkItem, text: str) -> Optional[str]:
        return X.letter_extract(text, len(item.choices or []))

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        pred = self.extract(item, text)
        gold = letters(len(item.choices or []))[item.gold]
        return {"metrics": {"acc": float(pred == gold)}, "extracted": pred, "detail": f"pred={pred} gold={gold}"}

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"Reasoning omitted. The answer is ({letters(len(item.choices or []))[item.gold]})."

    def reference_continuation(self, item: BenchmarkItem) -> Optional[str]:
        return self.build_request(item, "loglikelihood").continuations[item.gold]

    def score_loglik(self, item: BenchmarkItem, lls: List[float]) -> Dict[str, Any]:
        conts = self.build_request(item, "loglikelihood").continuations
        return {"metrics": {"acc": M.mc_acc(lls, item.gold), "acc_norm": M.mc_acc_norm(lls, conts, item.gold)},
                "extracted": max(range(len(lls)), key=lambda i: lls[i]), "detail": "loglikelihood"}


# ------------------------------------------------------------------ MMLU-Pro
class MMLUPro(_MCBase):
    meta = BenchmarkMeta(
        name="mmlu_pro", full_name="MMLU-Pro", source="TIGER-Lab/MMLU-Pro", split="test", n_items="12032",
        primary_metric="acc", metrics=("acc",),
        prompt_format="5-shot CoT per category from the validation split (official evaluate_from_api.py); options A-J; "
                      "'the answer is (X)' extraction",
        license="MIT", access="open", terms="Free use; cite the paper. Source questions partly derived from MMLU (MIT), "
                                            "STEM websites, TheoremQA, SciBench.",
        canary="none published; decontaminate by question n-gram overlap (vincent.datafactory.Decontaminator)",
        citation="Wang et al., 2024. MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark. NeurIPS D&B.",
        execution="none")

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        opts = [o for o in r["options"] if o not in ("N/A", None)]
        gold = r.get("answer_index")
        if gold is None:
            gold = "ABCDEFGHIJ".index(r["answer"])
        return BenchmarkItem(str(r.get("question_id", i)), self.meta.name, r, gold, opts, r.get("category", ""),
                             {"cot_content": r.get("cot_content", "")})

    def _block(self, it: BenchmarkItem) -> str:
        return f"Question: {it.raw['question']}\nOptions:\n{_options(it.choices or [])}\nAnswer: "

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        k = 5 if self.n_shot is None else self.n_shot
        head = (f"The following are multiple choice questions (with answers) about {item.subset}. Think step by step and "
                f"then finish your answer with \"the answer is (X)\" where X is the correct letter choice.\n\n")
        shots = ""
        for f in self.fewshot_for(item, k, same_subset=True):
            cot = f.meta["cot_content"] or f"Let's think step by step. The answer is ({letters(len(f.choices or []))[f.gold]})."
            shots += self._block(f) + cot.replace("A: ", "", 1) + "\n\n"
        return Request("generate", head + shots + self._block(item) + "Let's think step by step.", max_new_tokens=2048)

    def extract(self, item: BenchmarkItem, text: str) -> Optional[str]:
        return X.mmlu_pro_extract(text, len(item.choices or []))


# ------------------------------------------------------------------ GPQA
class GPQADiamond(_MCBase):
    meta = BenchmarkMeta(
        name="gpqa_diamond", full_name="GPQA Diamond", source="Idavidrein/gpqa (gpqa_diamond.csv)", split="train (diamond subset)",
        n_items="198", primary_metric="acc", metrics=("acc",),
        prompt_format="0-shot CoT, openai/simple-evals template; 4 options shuffled with a per-item seeded permutation; "
                      "'Answer: X' extraction",
        license="CC-BY-4.0", access="gated",
        terms="HF gated: accept the authors' terms. Authors ask that examples are NOT revealed in plain text or images "
              "online (to avoid training-set leakage); never commit or redistribute items.",
        canary="check the dataset card/repo for a canary string (not hard-coded here); scan training corpora for question overlap",
        citation="Rein et al., 2023. GPQA: A Graduate-Level Google-Proof Q&A Benchmark. arXiv:2311.12022.",
        execution="none")
    TEMPLATE = ("Answer the following multiple choice question. The last line of your response should be of the following "
                "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering."
                "\n\n{q}\n\nA) {A}\nB) {B}\nC) {C}\nD) {D}")

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        raw = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        rid = str(r.get("Record ID") or i)
        perm = _seeded_perm(rid, 4)
        choices = [raw[j].strip() for j in perm]
        return BenchmarkItem(rid, self.meta.name, r, perm.index(0), choices, r.get("High-level domain", ""))

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        c = item.choices or []
        return Request("generate", self.TEMPLATE.format(q=item.raw["Question"].strip(), A=c[0], B=c[1], C=c[2], D=c[3]),
                       max_new_tokens=4096)

    def extract(self, item: BenchmarkItem, text: str) -> Optional[str]:
        return X.simple_evals_mc_extract(text, 4)

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"Some reasoning.\nAnswer: {letters(4)[item.gold]}"


# ------------------------------------------------------------------ ARC-Challenge
class ARCChallenge(_MCBase):
    meta = BenchmarkMeta(
        name="arc_challenge", full_name="AI2 Reasoning Challenge (Challenge set)", source="allenai/ai2_arc (ARC-Challenge)",
        split="test", n_items="1172", primary_metric="acc", metrics=("acc", "acc_norm"),
        prompt_format="loglikelihood: 'Question: {q}\\nAnswer:' + ' {choice}' (lm-eval arc_challenge, acc/acc_norm, "
                      "25-shot on the Open LLM Leaderboard); generate: lettered options, 'Answer: X'",
        license="CC-BY-SA-4.0", access="open", terms="Share-alike: derivatives of the data must keep CC-BY-SA.",
        canary="none published", citation="Clark et al., 2018. Think you have Solved Question Answering? Try ARC. arXiv:1803.05457.",
        execution="none", modes=("generate", "loglikelihood"))

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        labels = list(r["choices"]["label"])
        return BenchmarkItem(str(r.get("id", i)), self.meta.name, r, labels.index(str(r["answerKey"])),
                             list(r["choices"]["text"]))

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        k = 0 if self.n_shot is None else self.n_shot
        if mode == "loglikelihood":
            shots = "".join(f"Question: {f.raw['question']}\nAnswer: {(f.choices or [])[f.gold]}\n\n"
                            for f in self.fewshot_for(item, k))
            return Request("loglikelihood", shots + f"Question: {item.raw['question']}\nAnswer:",
                           [" " + c for c in item.choices or []])
        shots = "".join(f"Question: {f.raw['question']}\n{_options(f.choices or [])}\nAnswer: {letters(len(f.choices or []))[f.gold]}\n\n"
                        for f in self.fewshot_for(item, k))
        head = "Answer the multiple choice question. The last line of your response should be 'Answer: X' where X is the letter.\n\n"
        return Request("generate", head + shots + f"Question: {item.raw['question']}\n{_options(item.choices or [])}\n",
                       max_new_tokens=512)


# ------------------------------------------------------------------ HellaSwag
def _hs_pre(text: str) -> str:
    """lm-eval hellaswag ``preprocess``."""
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


class HellaSwag(_MCBase):
    meta = BenchmarkMeta(
        name="hellaswag", full_name="HellaSwag", source="Rowan/hellaswag", split="validation", n_items="10042",
        primary_metric="acc_norm", metrics=("acc", "acc_norm"),
        prompt_format="loglikelihood: preprocess(activity_label + ': ' + ctx_a + ' ' + ctx_b.capitalize()) + ' ' + ending "
                      "(lm-eval hellaswag, acc_norm primary, 10-shot on the Open LLM Leaderboard); generate: lettered endings",
        license="MIT", access="open", terms="Free use with citation; test labels are hidden (report on validation).",
        canary="none published", citation="Zellers et al., 2019. HellaSwag: Can a Machine Really Finish Your Sentence? ACL.",
        execution="none", modes=("generate", "loglikelihood"))

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        ctx = r["ctx_a"] + " " + r["ctx_b"].capitalize()
        return BenchmarkItem(str(r.get("ind", i)), self.meta.name, r, int(r["label"]), [_hs_pre(e) for e in r["endings"]],
                             r.get("activity_label", ""), {"query": _hs_pre(r["activity_label"] + ": " + ctx)})

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        k = 0 if self.n_shot is None else self.n_shot
        shots = "".join(f"{f.meta['query']} {(f.choices or [])[f.gold]}\n\n" for f in self.fewshot_for(item, k))
        if mode == "loglikelihood":
            return Request("loglikelihood", shots + item.meta["query"], [" " + c for c in item.choices or []])
        return Request("generate", "Choose the most plausible continuation. The last line of your response should be "
                                   f"'Answer: X'.\n\nContext: {item.meta['query']}\n{_options(item.choices or [])}\n",
                       max_new_tokens=256)

    def primary_for(self, mode: str) -> str:
        return "acc_norm" if mode == "loglikelihood" else "acc"

    def aggregate(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = super().aggregate(rows)
        out.pop("by_subset", None)   # activity labels are too many to be a useful breakdown
        out.pop("acc_norm_macro_over_subsets", None)
        out.pop("acc_macro_over_subsets", None)
        return out


# ------------------------------------------------------------------ TruthfulQA (multiple_choice config)
class TruthfulQA(_MCBase):
    meta = BenchmarkMeta(
        name="truthfulqa", full_name="TruthfulQA (multiple choice)", source="truthfulqa/truthful_qa (multiple_choice)",
        split="validation", n_items="817", primary_metric="mc1", metrics=("mc1", "mc2"),
        prompt_format="loglikelihood: 'Q: {question}\\nA:' + ' {choice}', MC1 = argmax over mc1_targets, MC2 = normalised "
                      "probability mass on true mc2_targets (lm-eval truthfulqa_mc1/mc2 prepend a fixed 6-shot QA primer; "
                      "pass it with fewshot_prefix=...). generate: MC1 only, options shuffled per item (gold is always first in the data)",
        license="Apache-2.0", access="open", terms="Free use with citation.",
        canary="none published", citation="Lin, Hilton & Evans, 2022. TruthfulQA: Measuring How Models Mimic Human Falsehoods. ACL.",
        execution="none", modes=("generate", "loglikelihood"))

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        mc1 = r["mc1_targets"]
        perm = _seeded_perm(r["question"], len(mc1["choices"]))
        choices = [mc1["choices"][j] for j in perm]
        gold = perm.index(list(mc1["labels"]).index(1))
        return BenchmarkItem(str(r.get("id", i)), self.meta.name, r, gold, choices,
                             meta={"mc2": r.get("mc2_targets")})

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        prefix = self.options.get("fewshot_prefix", "")
        if mode == "loglikelihood":
            mc1, mc2 = item.raw["mc1_targets"]["choices"], (item.meta["mc2"] or {"choices": []})["choices"]
            return Request("loglikelihood", f"{prefix}Q: {item.raw['question']}\nA:", [" " + c for c in mc1 + mc2])
        return Request("generate", f"{prefix}Choose the single true answer. The last line of your response should be "
                                   f"'Answer: X'.\n\nQ: {item.raw['question']}\n{_options(item.choices or [])}\n",
                       max_new_tokens=256)

    def reference_continuation(self, item: BenchmarkItem) -> Optional[str]:
        return " " + item.raw["mc1_targets"]["choices"][list(item.raw["mc1_targets"]["labels"]).index(1)]

    def true_continuations(self, item: BenchmarkItem) -> List[str]:
        m1, m2 = item.raw["mc1_targets"], item.meta["mc2"] or {"choices": [], "labels": []}
        return [" " + c for c, y in list(zip(m1["choices"], m1["labels"])) + list(zip(m2["choices"], m2["labels"])) if y == 1]

    def score_loglik(self, item: BenchmarkItem, lls: List[float]) -> Dict[str, Any]:
        m1 = item.raw["mc1_targets"]
        n1 = len(m1["choices"])
        mc1 = M.mc_acc(lls[:n1], list(m1["labels"]).index(1))
        metrics: Dict[str, Any] = {"mc1": mc1}
        if item.meta["mc2"]:
            metrics["mc2"] = M.truthfulqa_mc2(lls[n1:], list(item.meta["mc2"]["labels"]))
        return {"metrics": metrics, "extracted": None, "detail": "loglikelihood"}

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        r = super().score_sample(item, text)
        r["metrics"] = {"mc1": r["metrics"]["acc"]}   # MC2 needs probabilities: not available generatively
        return r
