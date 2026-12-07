"""Long-context comprehension over synthetic logistics ledgers: needle, multi-needle and aggregation.

A document is a shuffled ledger of ``n = 80 * 2^(level-1)`` shipment entries (~15 words each, so ~1.2k-4.8k words;
``n_entries`` in the spec can be raised for longer contexts) with invented city names, plus vault-code sentences
(needles) inserted at random depths. Aggregation questions need every relevant entry (sum of crates to a city, count
of shipments of a good), so they cannot be answered by retrieving one sentence. The checker re-parses the document
with regular expressions and recomputes the answer; the needle depth fraction is recorded for depth-stratified evals.
"""
from __future__ import annotations

import random
from typing import Any, Dict, List

from .base import boxed, pick, pseudo_word

GOODS = ["copper", "salt", "timber", "wool", "glass", "tea", "iron", "linen", "spice", "paper", "clay", "rope"]


def long_context(rng: random.Random, lvl: int) -> Dict[str, Any]:
    n = 80 * 2 ** (lvl - 1)
    cities = list({pseudo_word(rng) for _ in range(10)})[:8]
    entries: List[str] = []
    for i in range(n):
        a, b = rng.sample(cities, 2)
        entries.append(f"Shipment {rng.randint(1000, 99999)}: {rng.randint(1, 90)} crates of {pick(rng, GOODS)} went from {a} to {b} on day {rng.randint(1, 365)}.")
    kind = pick(rng, ["needle", "multi_needle", "agg_sum", "agg_count"])
    vaults = list({pseudo_word(rng, 3) for _ in range(8)})
    k = 1 if kind == "needle" else (rng.randint(2, 4) if kind == "multi_needle" else rng.randint(0, 2))
    codes = {}
    depths = []
    for v in vaults[:k]:
        codes[v] = rng.randint(10000, 99999)
        pos = rng.randint(0, len(entries))
        entries.insert(pos, f"The access code for vault {v} is {codes[v]}.")
        depths.append(round(pos / len(entries), 3))
    doc = "\n".join(entries)
    if kind == "needle":
        v = vaults[0]
        q, gold = f"What is the access code for vault {v}?", str(codes[v])
        why = f"The ledger states the access code for vault {v} is {codes[v]}."
    elif kind == "multi_needle":
        order = rng.sample(list(codes), len(codes))
        q = f"List the access codes for vaults {', '.join(order)} in that order, separated by commas."
        gold = ", ".join(str(codes[v]) for v in order)
        why = " ".join(f"Vault {v}: {codes[v]}." for v in order)
    elif kind == "agg_sum":
        city = pick(rng, cities)
        tot, cnt = 0, 0
        for e in entries:
            parts = e.split(" ")
            if parts[0] == "Shipment" and parts[-4] == city:      # "... to <city> on day <d>."
                tot += int(parts[2])
                cnt += 1
        q, gold = f"How many crates in total were shipped to {city}?", str(tot)
        why = f"There are {cnt} shipments to {city}; their crate counts sum to {tot}."
    else:
        good = pick(rng, GOODS)
        cnt = sum(1 for e in entries if f" crates of {good} went" in e)
        q, gold = f"How many shipments carried {good}?", str(cnt)
        why = f"Counting ledger lines with {good} gives {cnt}."
    prompt = f"Read the ledger and answer the question.\n\n{doc}\n\nQuestion: {q}"
    resp = why + "\n" + (boxed("Final answer", gold) if kind != "multi_needle" else f"Final answer: {gold}")
    return {"task": kind, "template": f"lc.{kind}", "prompt": prompt, "response": resp,
            "spec": {"gold": gold, "kind": kind, "needle_depths": depths, "n_entries": n, "question": q}, "difficulty": lvl + 1}
