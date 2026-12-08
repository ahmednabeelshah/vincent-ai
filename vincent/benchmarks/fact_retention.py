"""Fact-retention evaluation for context compression, plus latency of the selection/compression paths.

Unlike ``reasoning_adaptive`` (irrelevant filler, so compression is lossless by construction) the context
here *contains the facts the query needs*, among near-miss distractor facts (same attribute of another
entity, another attribute of the same entity) and chat filler. Query kinds:

* ``lookup``  "What is the retry budget of Orion?"                       (one fact, by entity+attribute)
* ``reverse`` "Which service has a port of 8443?"                          (one fact, by number)
* ``sum``     "What is the port of Orion plus the port of Vega?"            (two facts)

Metrics per compressor and target ratio: (1) *retention*: every needed fact sentence survives
(reader-free, real); (2) *reader accuracy*: a deterministic extractive reader (SIMULATED stand-in for a
model; 100% on the uncompressed context by construction) answers from the compressed text and can be
misled by surviving distractors; (3) the achieved token ratio (protected compression may exceed the
budget, which is reported, not hidden). Compression, truncation and timing are the real code paths.
"""
from __future__ import annotations

import random
import re
import time

import numpy as np

from ..memory.compression import Compressed, compress, truncate_head
from ..memory.retrieval import BM25Index
from ..memory.text import count_tokens, entity_mentions, tokenize
from .reasoning_adaptive import FILLER

ENTITIES = ["Orion", "Vega", "Lyra", "Draco", "Cygnus", "Perseus", "Aquila", "Carina", "Hydra", "Pyxis",
            "Corvus", "Fornax", "Lepus", "Mensa", "Norma", "Pavo"]
ATTRS = ["port", "retry budget", "replica count", "timeout in seconds", "cache size in megabytes", "shard count"]
CHATTER = FILLER + [
    "Thanks, that makes sense to me.",
    "Can you double-check the wording in the summary before we send it?",
    "I will look into it after lunch and report back.",
    "The previous answer was helpful but a bit long.",
    "Let's keep the tone friendly in the customer email.",
    "We should revisit this once the new numbers are in.",
    "The service owners meet every Tuesday to review open issues.",
    "Please remember that configuration changes need a second reviewer.",
]
TEMPLATES = ["The {attr} of {ent} is {num}.", "{ent} runs with a {attr} of {num}.",
             "For {ent}, we set the {attr} to {num}.", "{ent}'s {attr} is {num} according to the runbook."]
INTROS = ["{ent} was reconfigured yesterday by the platform team.", "We migrated {ent} to the new cluster.",
          "{ent} had an incident review on Monday."]
PRONOUN = ["Its {attr} is now {num}.", "After that change its {attr} became {num}."]


def make_item(rng: random.Random, kind: str, n_sentences: int, n_ents: int = 10, n_attrs: int = 5,
              coref: float = 0.3) -> dict:
    """Facts (some split into an entity intro + a pronoun sentence), near-miss distractors and filler.

    ``meanings[i]`` is what sentence i says, for the simulated reader: None, ("intro", ent) or
    ("fact", ent-or-"IT", attr, num)."""
    ents = rng.sample(ENTITIES, n_ents)
    attrs = rng.sample(ATTRS, n_attrs)
    table = {(at, e): rng.randint(10, 9999) for at in attrs for e in ents}
    blocks = []                      # each block: list of (text, meaning); kept contiguous
    gold_blocks = {}
    for (at, e), v in table.items():
        if rng.random() < coref:
            blk = [(rng.choice(INTROS).format(ent=e), ("intro", e)),
                   (rng.choice(PRONOUN).format(attr=at, num=v), ("fact", "IT", at, v))]
        else:
            blk = [(rng.choice(TEMPLATES).format(attr=at, ent=e, num=v), ("fact", e, at, v))]
        gold_blocks[(at, e)] = blk
        blocks.append(blk)
    n_fact_sent = sum(len(b) for b in blocks)
    blocks += [[(rng.choice(CHATTER), None)] for _ in range(max(0, n_sentences - n_fact_sent))]
    rng.shuffle(blocks)
    pairs = [x for blk in blocks for x in blk]
    a0, e0, e1 = attrs[0], ents[0], ents[1]
    if kind == "lookup":
        q, answer, need = f"What is the {a0} of {e0}?", str(table[(a0, e0)]), [(a0, e0)]
    elif kind == "reverse":
        q, answer, need = f"Which service has a {a0} of {table[(a0, e0)]}?", e0, [(a0, e0)]
    else:
        q = f"What is the {a0} of {e0} plus the {a0} of {e1}?"
        answer, need = str(table[(a0, e0)] + table[(a0, e1)]), [(a0, e0), (a0, e1)]
    needed = [t for k in need for t, _ in gold_blocks[k]]
    return {"kind": kind, "query": q, "answer": answer, "needed": needed, "attr": a0,
            "sentences": [t for t, _ in pairs], "meanings": [m for _, m in pairs]}


def read(item: dict, kept) -> str:
    """SIMULATED reader: understands each kept sentence (via ``meanings``), resolves "its" to the most
    recent entity mentioned in the *kept* text, then answers; when the needed fact is missing it answers
    from the closest surviving distractor (same attribute), as a model plausibly would."""
    facts, last = [], None
    for i in sorted(kept):
        m = item["meanings"][i]
        if m is None:
            continue
        if m[0] == "intro":
            last = m[1]
            continue
        ent = last if m[1] == "IT" else m[1]
        if m[1] != "IT":
            last = m[1]
        facts.append((ent, m[2], m[3]))
    attr, q = item["attr"], item["query"]
    same_attr = [f for f in facts if f[1] == attr]
    if item["kind"] == "reverse":
        num = int(re.findall(r"\d+", q)[-1])
        hit = [f[0] for f in same_attr if f[2] == num]
        return (hit or [f[0] for f in same_attr] or [""])[0] or ""
    ents = entity_mentions(q)
    vals = []
    for e in (ents[:2] if item["kind"] == "sum" else ents[:1]):
        hit = [f[2] for f in same_attr if f[0] == e] or [f[2] for f in same_attr]
        if not hit:
            return ""
        vals.append(hit[0])
    return str(sum(vals))


def truncate_tail(sentences, budget: int) -> Compressed:
    """Keep the most recent sentences that fit (what a chat window does)."""
    total, used, kept = sum(count_tokens(s) for s in sentences), 0, []
    for i in range(len(sentences) - 1, -1, -1):
        n = count_tokens(sentences[i])
        if used + n > budget:
            break
        kept.append(i)
        used += n
    kept.sort()
    return Compressed(" ".join(sentences[i] for i in kept), kept, used, total)


COMPRESSORS = {
    "head": lambda q, s, b: truncate_head(s, b),
    "tail": lambda q, s, b: truncate_tail(s, b),
    "compress_unprotected": lambda q, s, b: compress(q, s, b, protect=False),
    "compress_protected": lambda q, s, b: compress(q, s, b, protect=True),
}


def evaluate(n_items: int = 120, ratios=(0.05, 0.1, 0.2, 0.35, 0.5), n_sentences: int = 300, seed: int = 0) -> dict:
    from ..improve.stats import wilson
    rng = random.Random(seed)
    items = [make_item(rng, kind, n_sentences) for kind in ("lookup", "reverse", "sum") for _ in range(n_items)]
    full_ok = np.mean([read(it, range(len(it["sentences"]))) == it["answer"] for it in items])
    out = {"n_items": len(items), "n_sentences": n_sentences, "reader_accuracy_uncompressed": float(full_ok),
           "results": {}}
    for name, fn in COMPRESSORS.items():
        out["results"][name] = {}
        for rho in ratios:
            rows = []
            for it in items:
                total = sum(count_tokens(s) for s in it["sentences"])
                c = fn(it["query"], it["sentences"], max(1, int(rho * total)))
                kept = {it["sentences"][i] for i in c.kept}
                rows.append({"kind": it["kind"], "retained": all(f in kept for f in it["needed"]),
                             "correct": read(it, c.kept) == it["answer"], "ratio": c.tokens / total,
                             "over": c.tokens > max(1, int(rho * total))})
            k_ret, k_ok, n = sum(r["retained"] for r in rows), sum(r["correct"] for r in rows), len(rows)
            out["results"][name][str(rho)] = {
                "retention": round(k_ret / n, 4), "retention_wilson95": [round(v, 4) for v in wilson(k_ret, n)],
                "reader_accuracy": round(k_ok / n, 4), "reader_wilson95": [round(v, 4) for v in wilson(k_ok, n)],
                "achieved_ratio_mean": round(float(np.mean([r["ratio"] for r in rows])), 4),
                "achieved_ratio_max": round(float(np.max([r["ratio"] for r in rows])), 4),
                "over_budget_rate": round(float(np.mean([r["over"] for r in rows])), 4),
                "reader_accuracy_by_kind": {k: round(float(np.mean([r["correct"] for r in rows if r["kind"] == k])), 4)
                                            for k in ("lookup", "reverse", "sum")},
            }
    return out


# ------------------------------------------------------------------ latency (real code paths)
def _compress_reference(query, sentences, budget, w_ent=1.0, w_rec=0.5, redundancy=2.0, alpha=0.5):
    """The previous O(n * k^2) greedy loop, kept only to measure the speed-up and check equal output."""
    lens = [count_tokens(s) for s in sentences]
    total = sum(lens)
    if total <= budget:
        return list(range(len(sentences)))
    idx = BM25Index()
    for s in sentences:
        idx.add(s)
    rel = idx.scores(query)
    ents = [e.lower() for e in entity_mentions(query)]
    n = len(sentences)
    toks = [set(tokenize(s)) for s in sentences]
    base = [float(rel[i]) + w_ent * sum(e in sentences[i].lower() for e in ents) + w_rec * i / max(n - 1, 1) for i in range(n)]
    chosen, used, remaining = [], 0, set(range(n))
    while remaining:
        best, bu = None, 0.0
        for i in remaining:
            if used + lens[i] > budget:
                continue
            red = max((len(toks[i] & toks[j]) / max(len(toks[i] | toks[j]), 1) for j in chosen), default=0.0)
            u = (base[i] - redundancy * red) / max(lens[i], 1) ** alpha
            if best is None or u > bu:
                best, bu = i, u
        if best is None or bu <= 0:
            break
        chosen.append(best)
        used += lens[best]
        remaining.discard(best)
    return sorted(chosen)


def _best_of(fn, repeat=3):
    best = float("inf")
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - t0)
    return best


def latency(seed: int = 0) -> dict:
    from .. import context_budget as cb
    rng = random.Random(seed)
    out = {"compress": [], "select_history": []}
    for n in (200, 1000, 3000):
        it = make_item(rng, "lookup", n)
        s, q = it["sentences"], it["query"]
        budget = int(0.3 * sum(count_tokens(x) for x in s))
        same = compress(q, s, budget, protect=False).kept == _compress_reference(q, s, budget)
        out["compress"].append({
            "sentences": n, "budget_tokens": budget, "identical_selection_unprotected": bool(same),
            "reference_s": round(_best_of(lambda: _compress_reference(q, s, budget), 1 if n > 1000 else 3), 4),
            "new_unprotected_s": round(_best_of(lambda: compress(q, s, budget, protect=False)), 4),
            "new_protected_s": round(_best_of(lambda: compress(q, s, budget, protect=True)), 4)})
    words = "alpha beta gamma deploy cluster parserFn radix_limit foo bar baz config token value".split()
    prose = " ".join(CHATTER)
    cases = {
        # 64 turns x 262144 chars (the MAX_HISTORY_CHARS budget) of prose with a few identifiers
        "prose_64x262k": [{"role": "user", "content": (prose + " The radix_limit is 47. ") * (262144 // (len(prose) + 24))}
                          for _ in range(64)],
        # adversarial: every word is identifier-like and many contain query terms with suffix digits
        "dense_identifiers_64x262k": [{"role": "user", "content": " ".join(
            rng.choice(words) + str(rng.randint(0, 999)) for _ in range(262144 // 8))} for _ in range(64)],
    }
    for name, turns in cases.items():
        for limit in (16, 64):
            args = (turns, "radix limit parser_fn deploy", limit, 262144)
            new = cb.select_history(*args)
            t_new = _best_of(lambda: cb.select_history(*args))
            cb.TermCounter.force_reference = True
            try:
                ref = cb.select_history(*args)
                t_ref = _best_of(lambda: cb.select_history(*args), 1)
            finally:
                cb.TermCounter.force_reference = False
            out["select_history"].append({"case": name, "limit": limit, "chars_total": sum(len(t["content"]) for t in turns),
                                          "identical_output": new == ref, "reference_s": round(t_ref, 4),
                                          "new_s": round(t_new, 4)})
    return out
