"""LongBench v1 (Bai et al., 2023): 21 long-context datasets, each with its own metric (THUDM/LongBench ``metrics.py``).

Data: ``THUDM/LongBench`` jsonl files ``<dataset>.jsonl`` (fields input, context, answers, length, dataset, language,
all_classes, _id). Prompts: the official ``config/dataset2prompt.json`` (pass ``dataset2prompt=<path>``) and
``config/dataset2maxlen.json``; without them a generic template is used and recorded as ``prompt_source=generic``
(numbers from the generic template are NOT comparable to published LongBench scores).

Scoring (per item: max over gold answers; per dataset: mean; reported on 0-1, LongBench papers report x100):
qa_f1 (narrativeqa, qasper, multifieldqa_en, hotpotqa, 2wikimqa, musique, triviaqa), rouge-L (gov_report, qmsum,
multi_news, samsum), classification (trec, lsht), retrieval (passage_retrieval_en/zh), count (passage_count),
code_sim (lcc, repobench-p), Chinese variants for multifieldqa_zh, dureader, vcsum. For trec/triviaqa/samsum/lsht the
prediction is truncated to its first line, as in the reference ``eval.py``. Over-long prompts are truncated in the
middle (head + tail kept) to ``max_prompt_tokens``, as in the reference ``pred.py``.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .. import metrics as M
from ..base import BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Request

DATASET_METRIC: Dict[str, str] = {
    "narrativeqa": "qa_f1", "qasper": "qa_f1", "multifieldqa_en": "qa_f1", "multifieldqa_zh": "qa_f1_zh",
    "hotpotqa": "qa_f1", "2wikimqa": "qa_f1", "musique": "qa_f1", "dureader": "rouge_zh", "gov_report": "rouge",
    "qmsum": "rouge", "multi_news": "rouge", "vcsum": "rouge_zh", "trec": "classification", "triviaqa": "qa_f1",
    "samsum": "rouge", "lsht": "classification", "passage_retrieval_en": "retrieval", "passage_count": "count",
    "passage_retrieval_zh": "retrieval_zh", "lcc": "code_sim", "repobench-p": "code_sim",
}
FIRST_LINE = {"trec", "triviaqa", "samsum", "lsht"}
_FN: Dict[str, Callable[[str, str, Dict[str, Any]], float]] = {
    "qa_f1": lambda p, g, r: M.qa_f1(p, g), "qa_f1_zh": lambda p, g, r: M.qa_f1_zh(p, g),
    "rouge": lambda p, g, r: M.rouge_l(p, g), "rouge_zh": lambda p, g, r: M.rouge_l_zh(p, g),
    "classification": lambda p, g, r: M.classification_score(p, g, r.get("all_classes") or []),
    "retrieval": lambda p, g, r: M.retrieval_score(p, g), "retrieval_zh": lambda p, g, r: M.retrieval_score(p, g, zh=True),
    "count": lambda p, g, r: M.count_score(p, g), "code_sim": lambda p, g, r: M.code_sim_score(p, g),
}
GENERIC_TEMPLATE = ("Read the following text and answer the question as concisely as possible.\n\n{context}\n\n"
                    "Question: {input}\nAnswer:")


def truncate_middle(text: str, max_tokens: int, tokenizer: Any = None) -> str:
    """Keep the first and last max_tokens/2 tokens. With no tokenizer, 1 token ~= 4 characters (stated approximation)."""
    if tokenizer is not None:
        ids = tokenizer.encode(text)
        if len(ids) <= max_tokens:
            return text
        h = max_tokens // 2
        return tokenizer.decode(ids[:h]) + tokenizer.decode(ids[-h:])
    lim = 4 * max_tokens
    if len(text) <= lim:
        return text
    return text[: lim // 2] + text[-lim // 2:]


class LongBench(BenchmarkAdapter):
    meta = BenchmarkMeta(
        name="longbench", full_name="LongBench (v1)", source="THUDM/LongBench", split="test (21 datasets)", n_items="4750",
        primary_metric="score", metrics=("score",),
        prompt_format="official per-dataset templates from config/dataset2prompt.json (0-shot; few-shot examples are part of "
                      "the context for trec/triviaqa/samsum/lsht), max_gen from dataset2maxlen.json, middle truncation to the "
                      "model window; per-dataset metric (F1 / ROUGE-L / classification / retrieval / count / code_sim)",
        license="MIT", access="open", terms="Free use with citation; contexts come from source datasets with their own licences.",
        canary="none published",
        citation="Bai et al., 2023. LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding. arXiv:2308.14508.",
        execution="none")
    binary_primary = False

    def __init__(self, *a: Any, dataset2prompt: Optional[str] = None, dataset2maxlen: Optional[str] = None,
                 max_prompt_tokens: int = 31500, tokenizer: Any = None, **kw: Any):
        self.prompts: Dict[str, str] = json.loads(Path(dataset2prompt).read_text()) if dataset2prompt else {}
        self.maxlen: Dict[str, int] = json.loads(Path(dataset2maxlen).read_text()) if dataset2maxlen else {}
        self.max_prompt_tokens, self.tokenizer = max_prompt_tokens, tokenizer
        super().__init__(*a, **kw)

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        ds = str(r.get("dataset") or r.get("_source_file", "")).removesuffix("_e")
        if ds not in DATASET_METRIC:
            raise ValueError(f"unknown LongBench dataset {ds!r}")
        return BenchmarkItem(str(r.get("_id", i)), self.meta.name, r, list(r["answers"]), subset=ds,
                             meta={"metric": DATASET_METRIC[ds]})

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        tpl = self.prompts.get(item.subset, GENERIC_TEMPLATE)
        prompt = truncate_middle(tpl.format(context=item.raw["context"], input=item.raw["input"]),
                                 self.max_prompt_tokens, self.tokenizer)
        return Request("generate", prompt, max_new_tokens=int(self.maxlen.get(item.subset, 128)))

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        pred = text.lstrip("\n").split("\n")[0] if item.subset in FIRST_LINE else text
        fn = _FN[item.meta["metric"]]
        s = max(fn(pred, str(g), item.raw) for g in item.gold)
        return {"metrics": {"score": s}, "extracted": None,
                "detail": f"{item.meta['metric']}={s:.3f} prompt_source={'official' if item.subset in self.prompts else 'generic'}"}

    def aggregate(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = super().aggregate(rows)
        out["score_macro_over_datasets"] = out.pop("score_macro_over_subsets", None)
        out["metric_by_dataset"] = {s: DATASET_METRIC[s] for s in out.get("by_subset", {})}
        out["prompt_source"] = "official" if self.prompts else "generic (not comparable to published LongBench)"
        return out

    def reference_response(self, item: BenchmarkItem) -> str:
        return str(item.gold[0])
