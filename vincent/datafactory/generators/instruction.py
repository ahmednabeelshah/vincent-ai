"""Multi-constraint instruction following (IFEval-style), checked constraint by constraint.

Construction: choose a compatible set of constraint *types* (formatting ones shape the text: bullets / paragraphs /
case / title / start / end phrases), compose the response from a sentence grammar (comma-free, so ``no_commas`` can
be offered), then instantiate numeric parameters consistently with the built text (e.g. ``min_words`` <= actual count
<= ``max_words``; forbidden words drawn from vocabulary absent from the text). The checker re-checks every constraint
with :func:`vincent.verifiers.check_constraint` plus two extra types (``keyword_count``, ``title``).
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

from .base import pick

TOPICS = {"rivers": ["river", "water", "current", "bank"], "markets": ["market", "stall", "trader", "price"],
          "libraries": ["library", "shelf", "reader", "silence"], "space travel": ["rocket", "orbit", "crew", "launch"],
          "bread baking": ["dough", "oven", "flour", "crust"], "storms": ["storm", "thunder", "cloud", "rain"],
          "gardens": ["garden", "soil", "seed", "bloom"], "trains": ["train", "station", "track", "ticket"],
          "chess": ["board", "pawn", "move", "opening"], "mountains": ["peak", "trail", "summit", "ridge"]}
ADJ = ["quiet", "bright", "old", "patient", "busy", "small", "steady", "curious", "warm", "distant", "careful", "simple"]
VERB = ["shapes", "teaches", "changes", "reveals", "rewards", "follows", "guides", "surprises", "connects", "invites"]
OBJ = ["every visitor", "the people nearby", "anyone who waits", "a careful observer", "young learners", "the whole town",
       "each new season", "the morning light", "those who listen", "the evening crowd"]
TAIL = ["over time", "without a sound", "in small ways", "day after day", "at its own pace", "when nobody watches",
        "more than expected", "in every season"]
FORBID_POOL = ["very", "really", "basically", "actually", "literally", "totally", "awesome", "stuff", "things", "nice"]


def _sentence(rng: random.Random, kw: List[str]) -> str:
    return f"The {pick(rng, ADJ)} {pick(rng, kw)} {pick(rng, VERB)} {pick(rng, OBJ)} {pick(rng, TAIL)}."


def instruction(rng: random.Random, lvl: int) -> Dict[str, Any]:
    topic = pick(rng, sorted(TOPICS))
    kws = TOPICS[topic]
    fmt = pick(rng, ["plain", "bullets", "paragraphs"])
    case = pick(rng, ["none", "none", "lower", "upper"])
    extras = rng.sample(["contains", "forbidden", "no_commas", "min_words", "max_words", "sentences_max", "keyword_count",
                         "title", "starts_with", "ends_with"], 1 + lvl)
    if case != "none":
        extras = [e for e in extras if e not in ("starts_with", "ends_with", "title")]
    if "title" in extras and "starts_with" in extras:
        extras.remove("starts_with")
    n = rng.randint(3, 4 + lvl)
    sents = [_sentence(rng, kws) for _ in range(n)]
    cons: List[Dict[str, Any]] = []
    instr: List[str] = []
    if fmt == "bullets":
        body = "\n".join(f"- {s}" for s in sents)
        cons.append({"type": "bullets", "n": n})
        instr.append(f"use exactly {n} bullet points")
    elif fmt == "paragraphs":
        p = rng.randint(2, min(4, n))
        cuts = sorted(rng.sample(range(1, n), p - 1))
        groups = [sents[a:b] for a, b in zip([0] + cuts, cuts + [n])]
        body = "\n\n".join(" ".join(g) for g in groups)
        cons.append({"type": "paragraphs", "n": p})
        instr.append(f"write exactly {p} paragraphs separated by blank lines")
    else:
        body = " ".join(sents)
    if "title" in extras:
        title = f"<<{pick(rng, ADJ).capitalize()} {kws[0].capitalize()}s>>"
        body = title + "\n\n" + body if fmt != "paragraphs" else title + "\n" + body
        cons.append({"type": "title"})
        instr.append("start with a title wrapped in double angle brackets like <<title>>")
    if "starts_with" in extras:
        phrase = pick(rng, ["Here is my answer.", "Let me begin.", "Consider this."])
        body = phrase + ("\n" if fmt != "plain" else " ") + body
        cons.append({"type": "starts_with", "s": phrase})
        instr.append(f"begin with the exact phrase '{phrase}'")
    if "ends_with" in extras:
        phrase = pick(rng, ["Thank you.", "That is all.", "End of note."])
        body = body + ("\n" if fmt != "plain" else " ") + phrase
        cons.append({"type": "ends_with", "s": phrase})
        instr.append(f"end with the exact phrase '{phrase}'")
    if case == "lower":
        body = body.lower()
        cons.append({"type": "lowercase"})
        instr.append("write entirely in lowercase letters")
    elif case == "upper":
        body = body.upper()
        cons.append({"type": "uppercase"})
        instr.append("write entirely in capital letters")
    words = len([w for w in body.replace("-", " ").split() if any(c.isalnum() for c in w)])
    low = body.lower()
    for e in extras:
        if e == "contains":
            w = [k for k in kws if k in low][:2] or [kws[0]]
            if w[0] not in low:
                continue
            cons.append({"type": "contains", "words": w})
            instr.append("mention the words " + " and ".join(f"'{x}'" for x in w))
        elif e == "forbidden":
            fw = [x for x in rng.sample(FORBID_POOL, 2) if x not in low.split()]
            cons.append({"type": "forbidden", "words": fw})
            instr.append("do not use the words " + " or ".join(f"'{x}'" for x in fw))
        elif e == "no_commas":
            cons.append({"type": "no_commas"})
            instr.append("do not use any commas")
        elif e == "min_words":
            m = max(1, words - rng.randint(0, 15))
            cons.append({"type": "min_words", "n": m})
            instr.append(f"use at least {m} words")
        elif e == "max_words":
            m = words + rng.randint(5, 40)
            cons.append({"type": "max_words", "n": m})
            instr.append(f"use at most {m} words")
        elif e == "sentences_max":
            m = n + 3 + rng.randint(0, 3)
            cons.append({"type": "sentences_max", "n": m})
            instr.append(f"use no more than {m} sentences")
        elif e == "keyword_count":
            kw = pick(rng, kws)
            c = sum(1 for t in low.replace(".", " ").replace("<", " ").replace(">", " ").split() if t == kw)
            cons.append({"type": "keyword_count", "word": kw, "n": c})
            instr.append(f"use the word '{kw}' exactly {c} times")
    q = f"Write a short piece about {topic}. Requirements: " + "; ".join(instr) + "."
    return {"task": "instruction", "template": f"if.{fmt}.{case}.{len(cons)}", "prompt": q, "response": body,
            "spec": {"constraints": cons}, "difficulty": len(cons)}
