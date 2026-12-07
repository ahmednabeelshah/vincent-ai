"""IFEval (Zhou et al., 2023): verifiable instruction following.

Four metrics, as in google-research/instruction_following_eval:
* prompt-level strict  : fraction of prompts whose response satisfies ALL its instructions;
* instruction-level strict : fraction of individual instructions satisfied (micro-average over instructions);
* loose variants       : an instruction counts as followed if ANY of 8 transformed responses passes - the response with
  the first line removed, the last line removed, both removed, each optionally with all '*' stripped (to forgive
  markdown and "Sure, here is..." preambles).

Implemented: 24 of the 25 instruction types. ``language:response_language`` needs ``langdetect``; when it is not
installed those instructions are reported as unsupported and their prompts are excluded from the prompt-level metric
(coverage is reported) - never silently counted as pass or fail. Approximations vs the reference: word/sentence
counting uses regexes instead of nltk's tokenizers; ``change_case:english_*`` checks case only (no language id).
"""
from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional

from ..base import BenchmarkAdapter, BenchmarkItem, BenchmarkMeta, Request


def _rel(n: int, relation: str, target: int) -> bool:
    if relation == "less than":
        return n < target
    if relation == "at least":
        return n >= target
    raise ValueError(f"unknown relation {relation!r}")


def _words(t: str) -> List[str]:
    return re.findall(r"\b\w+\b", t)


def _sentences(t: str) -> List[str]:
    t = re.sub(r"\b(Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.", r"\1<prd>", t)
    return [s for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()]


def _lang(t: str, language: str) -> Optional[bool]:
    try:
        import langdetect  # type: ignore
    except ImportError:
        return None
    try:
        return langdetect.detect(t) == language
    except Exception:  # noqa: BLE001 - langdetect raises on empty/ambiguous text; reference counts that as pass
        return True


def _postscript(t: str, marker: str) -> bool:
    low = t.lower()
    if marker == "P.P.S":
        rx = r"\s*p\.\s?p\.\s?s.*$"
    elif marker == "P.S.":
        rx = r"\s*p\.\s?s\..*$"
    else:
        rx = r"\s*" + re.escape(marker.lower()) + r".*$"
    return bool(re.findall(rx, low, flags=re.MULTILINE))


def _paragraphs_star(t: str, n: int) -> bool:
    parts = re.split(r"\s?\*\*\*\s?", t)
    k = len(parts)
    for i, p in enumerate(parts):
        if not p.strip():
            if i == 0 or i == len(parts) - 1:
                k -= 1
            else:
                return False
    return k == n


def _nth_paragraph(t: str, num_paragraphs: int, nth_paragraph: int, first_word: str) -> bool:
    paras = [p for p in re.split(r"\n\n", t)]
    k = sum(1 for p in paras if p.strip())
    nonempty = [p for p in paras if p.strip()]
    if k != num_paragraphs or nth_paragraph > k:
        return False
    w = nonempty[nth_paragraph - 1].strip().split()
    if not w:
        return False
    word = re.sub(r"[^\w]", "", w[0]).lower()
    return word == first_word.lower()


def _json(t: str) -> bool:
    v = t.strip()
    v = re.sub(r"^```(?:json|Json|JSON)?\s*", "", v)
    v = re.sub(r"```$", "", v).strip()
    try:
        json.loads(v)
        return True
    except ValueError:
        return False


def _highlights(t: str, n: int) -> bool:
    c = sum(1 for h in re.findall(r"\*[^\n\*]*\*", t) if h.strip("*").strip())
    c += sum(1 for h in re.findall(r"\*\*[^\n\*]*\*\*", t) if h.removeprefix("**").removesuffix("**").strip())
    return c >= n


def _bullets(t: str, n: int) -> bool:
    return len(re.findall(r"^\s*\*[^\*].*$", t, flags=re.M)) + len(re.findall(r"^\s*-.*$", t, flags=re.M)) == n


def _two_responses(t: str) -> bool:
    parts = t.split("******")
    valid = []
    for i, p in enumerate(parts):
        if not p.strip():
            if 0 < i < len(parts) - 1:
                return False
        else:
            valid.append(p.strip())
    return len(valid) == 2 and valid[0] != valid[1]


CHECKERS: Dict[str, Callable[..., Optional[bool]]] = {
    "punctuation:no_comma": lambda t: "," not in t,
    "detectable_format:number_highlighted_sections": lambda t, num_highlights: _highlights(t, num_highlights),
    "detectable_format:number_bullet_lists": lambda t, num_bullets: _bullets(t, num_bullets),
    "detectable_format:constrained_response": lambda t: any(o in t.strip() for o in
                                                           ("My answer is yes.", "My answer is no.", "My answer is maybe.")),
    "detectable_format:multiple_sections": lambda t, section_spliter, num_sections:
        len(re.split(r"\s?" + re.escape(section_spliter) + r"\s?\d+\s?", t)) - 1 >= num_sections,
    "detectable_format:json_format": _json,
    "detectable_format:title": lambda t: any(x.lstrip("<").rstrip(">").strip() for x in re.findall(r"<<[^\n]+>>", t)),
    "length_constraints:number_words": lambda t, num_words, relation: _rel(len(_words(t)), relation, num_words),
    "length_constraints:number_sentences": lambda t, num_sentences, relation: _rel(len(_sentences(t)), relation, num_sentences),
    "length_constraints:number_paragraphs": lambda t, num_paragraphs: _paragraphs_star(t, num_paragraphs),
    "length_constraints:nth_paragraph_first_word": _nth_paragraph,
    "detectable_content:number_placeholders": lambda t, num_placeholders: len(re.findall(r"\[.*?\]", t)) >= num_placeholders,
    "detectable_content:postscript": lambda t, postscript_marker: _postscript(t, postscript_marker),
    "combination:two_responses": _two_responses,
    "combination:repeat_prompt": lambda t, prompt_to_repeat: t.strip().lower().startswith(prompt_to_repeat.strip().lower()),
    "startend:end_checker": lambda t, end_phrase: t.strip().strip('"').lower().endswith(end_phrase.strip().lower()),
    "startend:quotation": lambda t: len(t.strip()) > 1 and t.strip()[0] == '"' and t.strip()[-1] == '"',
    "change_case:capital_word_frequency": lambda t, capital_frequency, capital_relation:
        _rel(sum(1 for w in _words(t) if w.isupper()), capital_relation, capital_frequency),
    "change_case:english_capital": lambda t: t.isupper(),
    "change_case:english_lowercase": lambda t: t.islower(),
    "keywords:existence": lambda t, keywords: all(re.search(re.escape(k), t, re.I) for k in keywords),
    "keywords:frequency": lambda t, keyword, frequency, relation: _rel(len(re.findall(re.escape(keyword), t, re.I)), relation, frequency),
    "keywords:forbidden_words": lambda t, forbidden_words: not any(re.search(r"\b" + re.escape(w) + r"\b", t, re.I)
                                                                   for w in forbidden_words),
    "keywords:letter_frequency": lambda t, letter, let_frequency, let_relation:
        _rel(t.lower().count(letter.lower()), let_relation, let_frequency),
    "language:response_language": lambda t, language: _lang(t, language),
}


def loose_variants(t: str) -> List[str]:
    lines = t.split("\n")
    first = "\n".join(lines[1:]).strip()
    last = "\n".join(lines[:-1]).strip()
    both = "\n".join(lines[1:-1]).strip()
    base = [t, first, last, both]
    return base + [v.replace("*", "") for v in base]


def check_instruction(iid: str, text: str, kwargs: Dict[str, Any], loose: bool = False) -> Optional[bool]:
    """True/False, or None if the instruction type is unsupported in this environment."""
    fn = CHECKERS.get(iid)
    if fn is None:
        return None
    if loose:
        rs = [fn(v, **kwargs) if v.strip() else False for v in loose_variants(text)]
        return None if any(r is None for r in rs) else any(rs)
    return fn(text, **kwargs)


class IFEval(BenchmarkAdapter):
    meta = BenchmarkMeta(
        name="ifeval", full_name="IFEval", source="google/IFEval", split="train (the only split; 541 prompts)", n_items="541",
        primary_metric="prompt_strict", metrics=("prompt_strict", "prompt_loose", "inst_strict", "inst_loose"),
        prompt_format="0-shot: the raw prompt as a single user turn; responses checked by deterministic instruction checkers",
        license="Apache-2.0", access="open", terms="Free use with citation.", canary="none published",
        citation="Zhou et al., 2023. Instruction-Following Evaluation for Large Language Models. arXiv:2311.07911.",
        execution="none")
    binary_primary = True

    def parse(self, r: Dict[str, Any], i: int) -> BenchmarkItem:
        kws = [{k: v for k, v in (kw or {}).items() if v is not None} for kw in r["kwargs"]]
        return BenchmarkItem(str(r.get("key", i)), self.meta.name, r, None,
                             meta={"ids": list(r["instruction_id_list"]), "kwargs": kws})

    def build_request(self, item: BenchmarkItem, mode: str = "generate") -> Request:
        return Request("generate", item.raw["prompt"], max_new_tokens=1280)

    def score_sample(self, item: BenchmarkItem, text: str) -> Dict[str, Any]:
        strict = [check_instruction(i, text, kw) for i, kw in zip(item.meta["ids"], item.meta["kwargs"])]
        loose = [check_instruction(i, text, kw, loose=True) for i, kw in zip(item.meta["ids"], item.meta["kwargs"])]
        sup = [s is not None for s in strict]
        n = sum(sup)
        full = all(sup)
        m = {"prompt_strict": float(all(strict)) if full else None, "prompt_loose": float(all(loose)) if full else None,
             "inst_strict_k": float(sum(bool(s) for s in strict if s is not None)),
             "inst_loose_k": float(sum(bool(s) for s in loose if s is not None)), "inst_n": float(n),
             "inst_unsupported": float(len(sup) - n)}
        return {"metrics": m, "extracted": None,
                "detail": ",".join(f"{i}={'NA' if s is None else int(s)}" for i, s in zip(item.meta["ids"], strict))}

    def aggregate(self, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        def mean(key: str) -> Optional[float]:
            v = [r["metrics"][key] for r in rows if r["metrics"].get(key) is not None]
            return sum(v) / len(v) if v else None
        n = sum(r["metrics"]["inst_n"] for r in rows)
        out = {"prompt_strict": mean("prompt_strict"), "prompt_loose": mean("prompt_loose"),
               "inst_strict": sum(r["metrics"]["inst_strict_k"] for r in rows) / n if n else None,
               "inst_loose": sum(r["metrics"]["inst_loose_k"] for r in rows) / n if n else None,
               "n_prompts_scored": sum(r["metrics"].get("prompt_strict") is not None for r in rows),
               "n_instructions_unsupported": sum(r["metrics"]["inst_unsupported"] for r in rows)}
        return out

    def reference_response(self, item: BenchmarkItem) -> str:
        ref = item.raw.get("_fixture_reference_response")
        if ref is None:
            raise ValueError("IFEval has no gold responses; the oracle is only available for fixtures")
        return ref
