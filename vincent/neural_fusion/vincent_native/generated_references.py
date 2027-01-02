"""Deterministic arithmetic reference expansion. All examples are fictitious, not trade advice.
Train and validation use disjoint parameter bands and never read frozen test data.
"""
from fractions import Fraction
import hashlib
import json
import random

FAMILIES = ("funding", "margin", "microstructure", "pnl", "research", "risk", "scanner", "sizing")
VERSION = "vincent-generated-arithmetic-v1"


def solve(family, p):
    """Exact rational calculation; answer unit is included in the prompt."""
    a, b, c = p["a"], p["b"], p["c"]
    if family == "funding":
        return Fraction(a * b * c, 10000)
    if family == "margin":
        return Fraction(a, b)
    if family == "microstructure":
        return Fraction(20000 * b, 2 * a + b)
    if family == "pnl":
        return Fraction((b - c) * a)
    if family == "research":
        return Fraction(100 * b, b + c)
    if family == "risk":
        return Fraction(100 * b, a)
    if family == "scanner":
        return int(b >= c and a > b)
    if family == "sizing":
        return Fraction(a, b)
    raise ValueError("Unknown family")


def round_4(value):
    # Exact round-to-nearest, ties away from zero, with no float conversion.
    q = Fraction(value)
    n, d = abs(q.numerator) * 10000, q.denominator
    k, rem = divmod(n, d)
    k += int(2 * rem >= d)
    sign = "-" if q < 0 and k else ""
    return f"{sign}{k // 10000}.{k % 10000:04d}"


def describe(family, p):
    a, b, c = p["a"], p["b"], p["c"]
    if family == "funding":
        return (f"A hypothetical long perpetual has fixed notional {a} USDT, pays {b} basis points each funding interval, and is held for {c} intervals. Ignore all other costs. Find total funding paid in USDT.",
                f"Funding paid = {a} × {b}/10000 × {c}.")
    if family == "margin":
        return (f"In a simplified isolated margin calculation, notional is {a} USDT and leverage is {b}x. Ignore maintenance margin and fees. Find initial margin in USDT.",
                f"Initial margin = {a}/{b}.")
    if family == "microstructure":
        return (f"A fictitious order book has best bid {a} and best ask {a+b}. Compute the full quoted spread in basis points of midpoint.",
                f"Midpoint = ({a}+{a+b})/2. Spread bps = 10000 × {b}/midpoint.")
    if family == "pnl":
        return (f"A hypothetical position has {a} units, gross gain {b} USDT per unit and total cost {c} USDT per unit. Find net PnL in USDT.",
                f"Net PnL = {a} × ({b}−{c}).")
    if family == "research":
        return (f"A paper-only experiment has {b} winning and {c} losing closed observations, no ties. Calculate win rate in percent, not expected profitability.",
                f"Win rate = 100 × {b}/({b}+{c}).")
    if family == "risk":
        return (f"A fictitious paper portfolio peaks at {a} USDT and then loses {b} USDT. Calculate the drawdown from that peak as a positive percent.",
                f"Drawdown = 100 × {b}/{a}.")
    if family == "scanner":
        return (f"A toy scanner accepts only if final volume {b} is at least threshold {c} and price metric {a} is strictly greater than {b}. Output 1 for pass, 0 for reject. This is a logic exercise, not a trading signal.",
                f"Check ({b} >= {c}) AND ({a} > {b}).")
    if family == "sizing":
        return (f"A fictitious risk-budget exercise assigns {a} USDT total loss budget and {b} USDT loss per unit. Ignore fees, slippage and lot rounding. Calculate units allowed by this simplified formula.",
                f"Units = {a}/{b}.")
    raise ValueError("Unknown family")


def generate_reference_rows(per_family_train=128, per_family_validation=32):
    if not 1 <= per_family_train <= 4096 or not 1 <= per_family_validation <= 1024:
        raise ValueError("Generated corpus bounds")
    rows, seen = [], set()
    for split, count, seed, band in (("train", per_family_train, 261213, 1000),
                                     ("validation", per_family_validation, 261214, 100000)):
        rng = random.Random(seed)
        for family in FAMILIES:
            accepted = 0
            while accepted < count:
                a = band + rng.randrange(1, 90000 if split == "validation" else 9000)
                b = rng.randrange(1, 200)
                c = rng.randrange(1, 200)
                # Put a distinctive parameter band in every family, including ratios.
                if family == "research":
                    b = a
                if family == "scanner":
                    b = a + rng.choice((-1, 0, 1))
                    c = b + rng.choice((-1, 0, 1))
                p = {"a": a, "b": b, "c": c}
                prompt, explanation = describe(family, p)
                prompt += " Give the result rounded to four decimal places on a final ANSWER: line."
                key = hashlib.sha256(prompt.encode()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                value = round_4(solve(family, p))
                rows.append({"id": "generated:" + key, "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": explanation + "\nANSWER: " + value}
                ], "provenance": {"split": split, "source_kind": "generated_reference",
                  "generator": VERSION, "family": family, "params": p, "exact_answer": value}})
                accepted += 1
    return rows


def verify_generated_rows(rows):
    seen, counts = set(), {}
    for row in rows:
        p = row["provenance"]
        if p.get("generator") != VERSION or p["source_kind"] != "generated_reference":
            raise ValueError("Unexpected generator provenance")
        family, split = p["family"], p["split"]
        prompt, explanation = describe(family, p["params"])
        prompt += " Give the result rounded to four decimal places on a final ANSWER: line."
        value = round_4(solve(family, p["params"]))
        key = hashlib.sha256(prompt.encode()).hexdigest()
        if split not in ("train", "validation") or key in seen or row["id"] != "generated:" + key:
            raise ValueError("Generated split or identity mismatch")
        a = p["params"]["a"]
        if not ((split == "train" and 1000 < a < 10000) or (split == "validation" and 100000 < a < 190000)):
            raise ValueError("Generated parameter-band leakage")
        if row["messages"] != [{"role": "user", "content": prompt},
                              {"role": "assistant", "content": explanation + "\nANSWER: " + value}] or p["exact_answer"] != value:
            raise ValueError("Generated answer mismatch")
        seen.add(key)
        counts.setdefault(split, {}).setdefault(family, 0)
        counts[split][family] += 1
    return {"generator": VERSION, "rows": len(rows), "split_family_counts": counts,
            "corpus_sha256": hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest(),
            "real_market_observations": False, "fresh_external_acceptance": False}
