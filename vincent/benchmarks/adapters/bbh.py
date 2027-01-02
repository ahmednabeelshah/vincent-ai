"""BIG-Bench Hard (Suzgun et al., 2022): 27 tasks, exact match, 3-shot chain-of-thought.

Data: the official repo's ``bbh/<task>.json`` files (``{"canary": ..., "examples": [{"input", "target"}]}``) or the
HF mirror ``lukaemon/bbh`` exported to jsonl, one file per task (the task name is the file stem). CoT exemplars:
``cot-prompts/<task>.txt`` from the official repo, passed as ``cot_prompts_dir``; without it the prompt is 0-shot CoT
(recorded in results, since 0-shot is not the official protocol).

Metric: exact match between the extracted answer (text after the last 'the answer is', trailing period removed) and
the target; multiple-choice targets '(B)' also accept a bare 'B'. Reported per task and macro-averaged over tasks.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..base import BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Request


def bbh_extract(text: str) -> Optional[str]:
    m = re.findall(r"(?i)the answer is\s*:?\s*(.+?)(?:\.\s*$|\.\s*\n|\n|$)", text.strip())
    if m:
        return m[-1].strip().strip("*").strip()
    lines = [l for l in text.strip().splitlines() if l.strip()]
    return lines[-1].strip() if lines else None


def bbh_match(pred: Optional[str], target: str) -> bool:
    if pred is None:
        return False
    p, t = pred.strip(), target.strip()
    if p == t:
        return True
    mc = re.fullmatch(r"\(([A-R])\)", t)
    if mc:
        mp = re.match(r"\(?([A-R])\)?(?:\W|$)", p)
        return bool(mp and mp.group(1) == mc.group(1))
    return p.lower().rstrip(".") == t.lower()


class BBH(BenchmarkAdapter):
    meta = BenchmarkMeta(
        name="bbh", full_name="BIG-Bench Hard", source="suzgunmirac/BIG-Bench-Hard (bbh/*.json, cot-prompts/*.txt); HF lukaemon/bbh",
        split="test (27 tasks)", n_items="6511", primary_metric="em", metrics=("em",),
        prompt_format="3-shot CoT from the official cot-prompts/<task>.txt + '\\n\\nQ: {input}\\nA: Let's think step by step.'; "
                      "answer = text after the last 'the answer is'; exact match; macro over tasks",
        license="MIT", access="open", terms="Free use with citation (derived from BIG-bench, Apache-2.0).",
        canary="each official task JSON carries the BIG-bench canary line under key 'canary'; the loader records it per item "
               "(item.meta['canary']) so training corpora can be scanned for it",
        citation="Suzgun et al., 2022. Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them. arXiv:2210.09261.",
        execution="none")

    def __init__(self, *a: Any, cot_prompts_dir: Optional[str] = None, **kw: Any):
        self.cot_dir = Path(cot_prompts_dir) if cot_prompts_dir else None
        super().__init__(*a, **kw)

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        task = str(r.get("task") or r.get("_source_file") or "")
        canary = (r.get("_file_meta") or {}).get("canary", "")
        return BenchmarkItem(f"{task}-{i}", self.meta.name, r, str(r["target"]), subset=task, meta={"canary": canary})

    def cot_prompt(self, task: str) -> str:
        if self.cot_dir is None:
            return ""
        p = self.cot_dir / f"{task}.txt"
        if not p.exists():
            raise FileNotFoundError(f"missing CoT prompt file {p}")
        txt = p.read_text(encoding="utf-8")
        return txt.split("-----", 1)[1].strip() if "-----" in txt else txt.strip()

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        shots = self.cot_prompt(item.subset)
        prefix = shots + "\n\n" if shots else ""
        return Request("generate", f"{prefix}Q: {item.raw['input']}\nA: Let's think step by step.", stop=["\n\nQ:"],
                       max_new_tokens=1024)

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        pred = bbh_extract(text)
        return {"metrics": {"em": float(bbh_match(pred, item.gold))}, "extracted": pred, "detail": f"pred={pred!r} gold={item.gold!r}"}

    def aggregate(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        out = super().aggregate(rows)
        out["em_macro_over_tasks"] = out.pop("em_macro_over_subsets", out.get("em", {}).get("mean"))
        return out

    def reference_response(self, item: BenchmarkItem) -> str:
        return f"Reasoning omitted. So the answer is {item.gold}."
