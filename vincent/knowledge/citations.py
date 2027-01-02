"""Evidence-based reasoning: does a cited passage support a claim?  Plus a labelled synthetic claim-evidence corpus.

Method (transparent feature pipeline, no learned model):
  1. Entity check: capitalised claim tokens (named entities) must occur in the passage, else UNSUPPORTED.
  2. Lexical entailment: coverage = |content(claim) ∩ content(passage)| / |content(claim)| over lower-cased,
     light-stemmed content words, with a small synonym table mapping both sides to canonical lemmas.  Low coverage
     (< tau) -> UNSUPPORTED (the passage is about something else).
  3. Number / date consistency: every number in the claim must appear in the passage (after normalising "52,000",
     "52 000", "3.5%", "3.5 percent").  A claim number absent from a passage that does state a number in the same
     sentence as the claim's anchor words -> CONTRADICTED (same slot, different value).
  4. Negation / polarity: parity of negation cues (not, no, never, n't, failed to, ...) and antonym direction pairs
     (rose/fell, increased/decreased, higher/lower, ...) are compared between the claim and the best-matching
     passage sentence; a mismatch -> CONTRADICTED.
  Otherwise SUPPORTED.
Citation audit: a claim whose cited source does not support it, but another available source does, is flagged
MISATTRIBUTED; if no source supports it, UNSUPPORTED / CONTRADICTED.
LIMITATION: polarity and slot alignment are sentence-level heuristics; they are not a general NLI model.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

STOP = set("""a an the of in on at to for from by with and or as is was were be been being are it its this that these
those than then which who whom whose what when where how during according report reported figure year compared
previous has had have do does did will would can could their there per""".split())
NEG = re.compile(r"\b(not|no|never|none|neither|nor|cannot|without|failed to|n't)\b|n't\b")
ANTONYMS = [("rose", "fell"), ("increase", "decrease"), ("higher", "lower"), ("more", "less"), ("gain", "loss"),
            ("grew", "shrank"), ("up", "down"), ("above", "below")]
SYN = {"rise": "rose", "risen": "rose", "climb": "rose", "climbed": "rose", "increased": "increase", "drop": "fell",
       "dropped": "fell", "decline": "fell", "declined": "fell", "decreased": "decrease", "fall": "fell",
       "staff": "employee", "workforce": "employee", "headcount": "employee", "inhabitant": "population",
       "resident": "population", "earnings": "revenue", "sales": "revenue", "income": "revenue"}


def stem(w: str) -> str:
    w = w.lower()
    w = SYN.get(w, w)
    for suf in ("ing", "es", "s"):
        if len(w) > 4 and w.endswith(suf) and not w.endswith("ss"):
            w = w[: -len(suf)]
            break
    return SYN.get(w, w)


def norm_numbers(t: str) -> List[str]:
    t = re.sub(r"(\d)[, ](?=\d{3}\b)", r"\1", t)
    t = re.sub(r"\s*(percent|per cent)\b", "%", t)
    return [x.rstrip(".") for x in re.findall(r"\d+(?:\.\d+)?%?", t)]


def content(t: str) -> List[str]:
    toks = re.findall(r"[A-Za-z]+", t)
    return [stem(w) for w in toks if w.lower() not in STOP and len(w) > 1]


def entities(t: str) -> Set[str]:
    words = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)*", t)
    return {w for w in words if w.lower() not in STOP and w.split()[0].lower() not in
            {"in", "the", "during", "according", "there", "it", "each", "every"}}


def polarity(t: str) -> Tuple[int, Dict[int, int]]:
    tl = t.lower()
    neg = len(NEG.findall(tl)) % 2
    words = {stem(w) for w in re.findall(r"[a-z]+", tl)}
    dirs: Dict[int, int] = {}
    for k, (p, n) in enumerate(ANTONYMS):
        if stem(p) in words or p in words:
            dirs[k] = 1
        elif stem(n) in words or n in words:
            dirs[k] = -1
    return neg, dirs


@dataclass
class SupportResult:
    label: str                  # supported | contradicted | unsupported
    coverage: float
    reasons: List[str] = field(default_factory=list)


def check_support(claim: str, passage: str, tau: float = 0.6) -> SupportResult:
    reasons: List[str] = []
    pl = passage.lower()
    missing = [e for e in entities(claim) if e.lower() not in pl]
    if missing:
        return SupportResult("unsupported", 0.0, [f"entity not in passage: {missing}"])
    cw = set(content(claim))
    pw = set(content(passage))
    cov = len(cw & pw) / max(1, len(cw))
    if cov < tau:
        return SupportResult("unsupported", cov, [f"low coverage {cov:.2f}"])
    sents = [s for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
    best = max(sents, key=lambda s: len(cw & set(content(s))))
    # number / date consistency (slot = best-aligned sentence)
    pnums, bnums = set(norm_numbers(passage)), set(norm_numbers(best))
    for x in norm_numbers(claim):
        if x not in pnums:
            if bnums - set(norm_numbers(claim)) or pnums:
                return SupportResult("contradicted", cov, [f"number {x} conflicts with passage {sorted(bnums or pnums)}"])
            return SupportResult("unsupported", cov, [f"number {x} not in passage"])
    # polarity: compare claim with the sentences that share its anchor words
    cneg, cdir = polarity(claim)
    rel = [s for s in sents if len(cw & set(content(s))) >= max(1, len(cw & set(content(best))) - 1)]
    pneg = polarity(" ".join(rel))[0] if rel else 0
    pdir: Dict[int, int] = {}
    for s in sents:
        pdir.update(polarity(s)[1])
    for k, d in cdir.items():
        if k in pdir and (pdir[k] * (-1 if pneg else 1)) != (d * (-1 if cneg else 1)):
            return SupportResult("contradicted", cov, [f"direction mismatch on {ANTONYMS[k]}"])
    if cneg != pneg and not cdir:
        return SupportResult("contradicted", cov, ["negation mismatch"])
    reasons.append("entities, numbers and polarity consistent")
    return SupportResult("supported", cov, reasons)


def lexical_baseline(claim: str, passage: str, tau: float = 0.6) -> str:
    cw = set(content(claim))
    return "supported" if len(cw & set(content(passage))) / max(1, len(cw)) >= tau else "unsupported"


@dataclass
class CitationAudit:
    claim: str
    cited: str
    label: str                  # supported | contradicted | unsupported | misattributed
    supporting_source: Optional[str] = None


def audit_citations(claims: Sequence[Tuple[str, str]], sources: Dict[str, str]) -> List[CitationAudit]:
    out = []
    for claim, sid in claims:
        r = check_support(claim, sources.get(sid, ""))
        if r.label == "supported":
            out.append(CitationAudit(claim, sid, "supported", sid))
            continue
        alt = next((k for k, p in sources.items() if k != sid and check_support(claim, p).label == "supported"), None)
        out.append(CitationAudit(claim, sid, "misattributed" if alt else r.label, alt))
    return out


# ------------------------------------------------------------------ synthetic corpus
ENT = ["Arvel", "Brinmoor", "Corvath", "Dunmere", "Elstow", "Farrow", "Galdin", "Hollin", "Ismere", "Jarrow"]
ATTR = {"population": "", "revenue": " million dollars", "employee": "", "rainfall": " mm"}
ATTR_WORD = {"population": "population", "revenue": "revenue", "employee": "number of employees", "rainfall": "annual rainfall"}
CLAIM_TPL = {
    "dev": {"num": "The {aw} of {e} was {v}{u} in {y}.", "dir": "The {aw} of {e} {d} in {y}.",
            "neg": "The {aw} of {e} did not {d0} in {y}."},
    "heldout": {"num": "In {y}, {e} recorded a {aw} of {v}{u}.", "dir": "{e} saw its {aw} {d} during {y}.",
                "neg": "During {y}, {e}'s {aw} never {d0}."},
}


@dataclass
class ClaimExample:
    claim: str
    passage: str
    label: str
    kind: str


def _passage(e: str, a: str, v: int, y: int, up: bool, other: Tuple[str, str, int]) -> str:
    oe, oa, ov = other
    return (f"According to the {y} report, the {ATTR_WORD[a]} of {e} was {v:,}{ATTR[a]}. "
            f"The figure {'rose' if up else 'fell'} compared with the previous year. "
            f"Separately, {oe} listed a {ATTR_WORD[oa]} of {ov:,}{ATTR[oa]}.")


def make_claims(n: int, seed: int, split: str = "dev") -> List[ClaimExample]:
    """Balanced over supported / contradicted / unsupported, with sub-kinds (number, date, direction, negation,
    other-attribute, other-entity)."""
    rng = random.Random(seed)
    T = CLAIM_TPL[split]
    out: List[ClaimExample] = []
    for i in range(n):
        e, oe = rng.sample(ENT, 2)
        a, oa = rng.sample(sorted(ATTR), 2)
        v, ov, y, up = rng.randint(100, 90000), rng.randint(100, 90000), rng.randint(1990, 2023), rng.random() < .5
        p = _passage(e, a, v, y, up, (oe, oa, ov))
        d, dn = ("rose", "fell") if up else ("fell", "rose")
        d0 = "rise" if up else "fall"
        fmt = dict(aw=ATTR_WORD[a], e=e, u=ATTR[a], y=y)
        lab = ["supported", "contradicted", "unsupported"][i % 3]
        if lab == "supported":
            kind = rng.choice(["num", "dir"])
            c = T[kind].format(v=f"{v:,}", d=d, **fmt)
        elif lab == "contradicted":
            kind = rng.choice(["num", "date", "dir", "neg"])
            if kind == "num":
                c = T["num"].format(v=f"{max(1, int(v * rng.choice([0.5, 0.8, 1.25, 2]))):,}", d=d, **fmt)
            elif kind == "date":
                fmt["y"] = y + rng.choice([-3, -1, 1, 2])
                c = T["num"].format(v=f"{v:,}", d=d, **fmt)
            elif kind == "dir":
                c = T["dir"].format(v=v, d=dn, **fmt)
            else:
                c = T["neg"].format(v=v, d0=d0, d=d, **fmt)
        else:
            kind = rng.choice(["other_attr", "other_entity"])
            if kind == "other_attr":
                a2 = next(x for x in sorted(ATTR) if x not in (a, oa))
                c = T["num"].format(aw=ATTR_WORD[a2], e=e, u=ATTR[a2], y=y, v=f"{rng.randint(100, 90000):,}", d=d)
            else:
                e3 = next(x for x in ENT if x not in (e, oe))
                c = T["num"].format(aw=ATTR_WORD[a], e=e3, u=ATTR[a], y=y, v=f"{v:,}", d=d)
        out.append(ClaimExample(c, p, lab, kind))
    return out
