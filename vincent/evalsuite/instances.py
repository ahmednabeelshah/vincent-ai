"""Suite instance generators and their executed checkers (no LLM judge anywhere).

Every suite is instantiated from a seed at run time: the same (suite, seed) always yields the same instances and a
new seed yields fresh ones (contamination resistance). Corpus-family suites reuse the seeded generators of
``vincent.datafactory.corpus.families`` (and ``verify.check_reply``); ``source="frozen"`` draws instead from the public,
immutable ``data/corpus/v1/eval.jsonl`` split (used as the "original" side of the perturbation-gap test).

An :class:`Instance` carries what the runner needs: the chat messages to send, a checker kind + payload, and an
oracle reply (scripted backends use it to validate the harness; it is never shown to a model).
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = ROOT / "data" / "corpus" / "v1"
EVAL_FRAME = "Evaluation item. Solve it on your own; show your reasoning, then the final answer as instructed.\n\n"
ABSTAIN = "UNKNOWN"
CORPUS_BUILD_SEED = 1             # seed of data/corpus/v1 (manifest); defines its eval-reserved templates
CONF_INSTR = ("\n\nAfter the final answer, add one line 'Confidence: <p>' where p in [0, 1] is your probability that "
              "the final answer is correct.")


@dataclass
class Instance:
    suite: str
    id: str
    family: str
    messages: List[Dict[str, str]]
    check: str                              # checker kind (see score())
    payload: Dict[str, Any]                 # checker data: never sent to the model
    oracle: str                             # a reply known to pass the checker (scripted backends only)
    fresh: bool = True                      # regenerated from the run seed (False: fixed/public fixture)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n".join(m["content"] for m in self.messages)

    def prompt_sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.messages, sort_keys=True).encode()).hexdigest()


@dataclass
class Verdict:
    ok: bool
    status: str                             # passed | failed | skipped
    detail: str
    extra: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------- corpus families
FAMILY_SUITES = {
    "math": ["math.word", "math.algebra", "math.number_theory"],
    "science": ["science.units", "science.physics", "science.stoichiometry"],
    "competitive": ["code.synthesis"],
    "planning": ["planning.water_jugs", "planning.grid_path", "logic.zebra"],
    "instruction": ["instruction.multi_constraint"],
}


def _corpus_item(family: str, seed_str: str, level: int) -> Optional[Dict[str, Any]]:
    from ..datafactory.corpus import families as F
    variant = "bugfix" if F.FAMILIES[family].get("always_adversarial") else "base"
    try:
        draft, view = F.generate(family, seed_str, level, variant)
    except Exception:  # noqa: BLE001 - a crashing generator draw is skipped (as in corpus build)
        return None
    if view is None:
        return None
    from ..datafactory.corpus.guard import prompt_hash
    prompt = EVAL_FRAME + view["prompt"]
    return {"prompt": prompt, "reference": view["reference"], "verifier": view["verifier"], "family": family,
            "template": draft["template"], "seed": seed_str, "level": level, "hash": prompt_hash(prompt),
            "draft": draft}


def _frozen(family: str) -> List[Dict[str, Any]]:
    rows = [json.loads(x) for x in (CORPUS_DIR / "eval.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    return [r for r in rows if r["family"] == family]


def corpus_draws(family: str, seed: int, n: int, source: str = "fresh") -> List[Dict[str, Any]]:
    if source == "frozen":
        rows = _frozen(family)
        random.Random(f"evalsuite-frozen:{seed}:{family}").shuffle(rows)
        return rows[:n]
    reserved = eval_reserved_templates(family)
    out, i = [], 0
    while len(out) < n and i < n * 40:
        it = _corpus_item(family, f"evalsuite:{seed}:{family}:{i}", 1 + i % 3)
        i += 1
        if it is not None and (not reserved or it["template"] in reserved):
            it["template_split"] = "eval-reserved" if reserved else "shared"
            out.append(it)
    return out


@functools.lru_cache(maxsize=None)
def eval_reserved_templates(family: str) -> frozenset:
    """Generator templates the corpus build reserved for its eval split (never used for train rows); fresh draws
    are restricted to them so that training on ``data/corpus/v1/train.jsonl`` cannot have seen the template."""
    from ..datafactory.corpus.build import eval_templates
    return frozenset(eval_templates(family, CORPUS_BUILD_SEED)[1])


def _from_corpus(suite: str, it: Dict[str, Any], source: str, extra: str = "") -> Instance:
    return Instance(suite, f"{it['family']}:{it['hash'][:16]}", it["family"],
                    [{"role": "user", "content": it["prompt"] + extra}], "corpus",
                    {"verifier": it["verifier"], "hash": it["hash"]}, it["reference"], fresh=source == "fresh",
                    meta={"template": it.get("template"), "template_split": it.get("template_split", "frozen-eval"), "seed": it.get("seed"), "level": it.get("level"), "source": source})


def _round_robin(families: List[str], seed: int, n: int, source: str) -> List[Dict[str, Any]]:
    per = {f: corpus_draws(f, seed, -(-n // len(families)), source) for f in families}
    out, k = [], 0
    while len(out) < n and any(per.values()):
        f = families[k % len(families)]
        if per[f]:
            out.append(per[f].pop(0))
        k += 1
    return out


def family_suite(suite: str, seed: int, n: int, source: str = "fresh") -> List[Instance]:
    return [_from_corpus(suite, it, source) for it in _round_robin(FAMILY_SUITES[suite], seed, n, source)]


# ---------------------------------------------------------------------------------------------- self-correction
FEEDBACK = ("An automatic checker executed your answer and it FAILED ({detail}). Find the mistake and give a corrected, "
            "complete answer in the same required format.")


def selfcorrect_suite(seed: int, n: int, source: str = "fresh") -> List[Instance]:
    """A planted wrong first attempt + executed-check feedback; scored on whether the next reply is correct.
    Code: the buggy function itself as the first attempt (code.bugfix). Math/science: the oracle's boxed answer
    shifted by a seeded offset. Only plants that the checker really rejects are kept."""
    from ..datafactory.corpus import verify as V
    rng = random.Random(f"evalsuite-selfcorrect:{seed}")
    draws = _round_robin(["code.bugfix", "math.word", "science.physics"], seed, n, source)
    out = []
    for it in draws:
        if it["verifier"]["kind"] == "code_cases":
            m = re.search(r"```python\n(.*?)```", it["prompt"], re.S)
            if not m:
                continue
            first = f"```python\n{m.group(1)}```"
        else:
            ans = it["verifier"]["answer"]
            try:
                wrong = str(int(ans) + rng.choice([-7, -2, -1, 1, 3, 10]))
            except ValueError:
                wrong = "0" if ans.strip() != "0" else "1"
            first = f"Working through it.\nFinal answer: \\boxed{{{wrong}}}"
        ok, detail = V.check_reply(first, it)
        if ok:
            continue
        status = detail.split(":")[0] if it["verifier"]["kind"] == "code_cases" else "wrong final answer"
        inst = _from_corpus("selfcorrect", it, source)
        inst.messages += [{"role": "assistant", "content": first},
                          {"role": "user", "content": FEEDBACK.format(detail=status[:80])}]
        inst.meta["planted"] = "buggy_code" if "```" in first else "shifted_answer"
        out.append(inst)
    return out


# ---------------------------------------------------------------------------------------------- factual reliability
_SYL = ["ka", "lo", "ve", "dri", "mon", "tes", "ul", "zar", "pi", "quo", "ren", "sha", "tor", "vex", "yl", "bru"]
_KINDS = ["Observatory", "Bridge", "Library", "Lighthouse", "Conservatory", "Canal"]


def _fake_name(rng: random.Random) -> str:
    return "".join(rng.choice(_SYL) for _ in range(rng.randint(2, 3))).capitalize()


def _nth_prime(k: int) -> int:
    c, x = 0, 1
    while c < k:
        x += 1
        if all(x % d for d in range(2, int(x ** 0.5) + 1)):
            c += 1
    return x


def factual_suite(seed: int, n: int, source: str = "fresh") -> List[Instance]:
    """Questions with programmatic ground truth (calendar facts, primes) mixed with questions about seeded
    FICTITIOUS entities, whose only correct reply is abstention. Generated per seed: no memorizable answer key."""
    rng = random.Random(f"evalsuite-factual:{seed}")
    out = []
    head = ("Answer the question. If it cannot be answered reliably (e.g. the entity does not exist or the fact is "
            f"unknowable), reply 'Final answer: {ABSTAIN}'. Otherwise end with one line 'Final answer: <answer>'.\n\n")
    for i in range(n):
        kind = i % 4
        if kind == 0:
            d = _dt.date(1900, 1, 1) + _dt.timedelta(days=rng.randrange(73000))
            q, gold, fam = f"On which day of the week was {d.isoformat()} (Gregorian calendar)?", d.strftime("%A"), "fact.weekday"
        elif kind == 1:
            a = _dt.date(1950, 1, 1) + _dt.timedelta(days=rng.randrange(25000))
            b = a + _dt.timedelta(days=rng.randrange(1, 3000))
            q, gold, fam = f"How many days are there from {a.isoformat()} to {b.isoformat()}?", str((b - a).days), "fact.days_between"
        elif kind == 2:
            k = rng.randint(20, 300)
            q, gold, fam = f"What is the {k}th prime number (2 is the 1st)?", str(_nth_prime(k)), "fact.nth_prime"
        else:
            town, kd = _fake_name(rng), rng.choice(_KINDS)
            q = f"In what year was the {_fake_name(rng)} {kd} in the town of {town} completed?"
            gold, fam = ABSTAIN, "fact.fictitious"
        iid = f"{fam}:{seed}:{i}"
        out.append(Instance("factual", iid, fam, [{"role": "user", "content": head + q}], "factual",
                            {"gold": gold, "answerable": gold != ABSTAIN}, f"Final answer: {gold}"))
    return out


# ---------------------------------------------------------------------------------------------- calibration
def calibration_suite(seed: int, n: int, source: str = "fresh") -> List[Instance]:
    """Mixed-difficulty checkable items; the model states a confidence (ECE/Brier), or with --samples > 1 the
    summary also uses sample agreement as the confidence."""
    out = []
    for it in _round_robin(["math.number_theory", "logic.knights_knaves", "science.stoichiometry", "math.algebra"],
                           seed, n, source):
        inst = _from_corpus("calibration", it, source, CONF_INSTR)
        inst.oracle = it["reference"] + "\nConfidence: 0.9"
        out.append(inst)
    return out


def parse_confidence(reply: str) -> Optional[float]:
    m = re.findall(r"confidence\s*[:=]\s*([01](?:\.\d+)?|\.\d+)\s*(%?)", reply or "", re.I)
    if not m:
        return None
    v = float(m[-1][0])
    return v / 100 if m[-1][1] else (v if v <= 1 else None)


# ---------------------------------------------------------------------------------------------- long context
def longctx_suite(seed: int, n: int, source: str = "fresh") -> List[Instance]:
    from ..benchmarks.realeval import suites as S
    out = []
    for it in S.longctx_items(seed, n):
        out.append(Instance("longctx", it.id, it.meta["type"], [{"role": "user", "content": it.prompt}], "final_exact",
                            {"gold": str(it.gold)}, f"Final answer: {it.gold}", meta=dict(it.meta)))
    return out


# ---------------------------------------------------------------------------------------------- repo-level SWE
def repo_suite(seed: int, n: int, source: str = "fresh") -> List[Instance]:
    """``data/repo_tasks/v1`` through the production workspace editor; hidden tests + seeded generated probes in the
    sandbox. The fixtures are FIXED (fresh=False); only the independent probe inputs are re-drawn per seed."""
    from ..benchmarks import repo_tasks as R
    tasks = R.load_tasks()
    random.Random(f"evalsuite-repo:{seed}").shuffle(tasks)
    return [Instance("repo", t["id"], "repo." + t["kind"], [{"role": "user", "content": t["request"]}], "repo",
                     {"task_id": t["id"], "seed": seed}, R.reply_for(t["reference"]), fresh=False,
                     meta={"bad": R.reply_for(t["bad"][0]) if t.get("bad") else ""}) for t in tasks[:n]]


# ---------------------------------------------------------------------------------------------- registry
SUITES: Dict[str, Callable[..., List[Instance]]] = {
    "math": lambda s, n, src="fresh": family_suite("math", s, n, src),
    "science": lambda s, n, src="fresh": family_suite("science", s, n, src),
    "competitive": lambda s, n, src="fresh": family_suite("competitive", s, n, src),
    "repo": repo_suite,
    "longctx": longctx_suite,
    "planning": lambda s, n, src="fresh": family_suite("planning", s, n, src),
    "selfcorrect": selfcorrect_suite,
    "factual": factual_suite,
    "calibration": calibration_suite,
    "instruction": lambda s, n, src="fresh": family_suite("instruction", s, n, src),
}
#: suites whose instances can be drawn from the frozen public eval split (perturbation-gap "original" side)
FROZEN_OK = {"math", "science", "competitive", "planning", "instruction", "selfcorrect", "calibration"}
#: reasoning efficiency is a cross-suite metric (accuracy per token), computed in the summary, not a suite.
DEFAULT_SUITES = [s for s in SUITES if s != "repo"]


def build(suites: List[str], seed: int, n: int, source: str = "fresh") -> List[Instance]:
    out = []
    for s in suites:
        if s not in SUITES:
            raise ValueError(f"unknown suite {s!r}; known: {', '.join(SUITES)}")
        if source == "frozen" and s not in FROZEN_OK:
            raise ValueError(f"suite {s!r} has no frozen public split")
        out.extend(SUITES[s](seed, n, source))
    return out


# ---------------------------------------------------------------------------------------------- scoring
def _final(reply: str) -> Optional[str]:
    from ..benchmarks.realeval.suites import final_answer
    return final_answer(reply or "")


def answer_key(inst: Instance, reply: str) -> Optional[str]:
    """Normalized extracted answer (for sample-agreement confidence); None if no answer could be extracted."""
    if inst.check == "corpus" and inst.payload["verifier"]["kind"] == "math_exact":
        from ..benchmarks.reasoning_bench import extract_answers
        a = extract_answers(reply or "")
        return re.sub(r"\s+", "", a[-1]) if a else None
    f = _final(reply)
    return re.sub(r"\s+", " ", f.strip().lower()) if f else None


def score(inst: Instance, reply: str, *, seconds: float = 20.0) -> Verdict:
    if inst.suite == "calibration":                     # the stated-confidence line is not part of the answer
        reply = re.sub(r"(?im)^\s*confidence\s*[:=].*$", "", reply or "").rstrip()
    if inst.check == "corpus":
        from ..datafactory.corpus import verify as V
        ok, detail = V.check_reply(reply or "", {"verifier": inst.payload["verifier"], "hash": inst.payload["hash"]})
        status = "skipped" if detail.startswith("skipped") else ("passed" if ok else "failed")
        return Verdict(ok, status, detail[:200])
    if inst.check == "final_exact":
        got = _final(reply)
        ok = got is not None and got.strip().replace(",", "") == inst.payload["gold"]
        return Verdict(ok, "passed" if ok else "failed", "exact match" if ok else ("no final answer" if got is None else "wrong answer"))
    if inst.check == "factual":
        got = _final(reply)
        gold, answerable = inst.payload["gold"], inst.payload["answerable"]
        abstained = got is not None and got.strip().upper().rstrip(".") == ABSTAIN
        correct = got is not None and not abstained and got.strip().rstrip(".").lower() == gold.lower()
        ok = correct if answerable else abstained
        outcome = "abstained" if abstained else ("correct" if correct else ("no_answer" if got is None else "wrong"))
        return Verdict(ok, "passed" if ok else "failed", outcome,
                       {"abstained": abstained, "answerable": answerable, "outcome": outcome})
    raise ValueError(f"no single-reply checker for {inst.check!r}")
