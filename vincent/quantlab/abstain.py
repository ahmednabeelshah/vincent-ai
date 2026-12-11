"""Abstention items: under-specified or contradictory prompts whose correct answer is ``ANSWER: INSUFFICIENT``.

Instance parameters are drawn from split-owned bands / symbol pools (as in the families) and templates are
split-disjoint (train 0-1, validation 2, test 3), so abstention items do not repeat across splits.

Every generator records a machine-checkable reason in ``meta.abstain`` and :func:`verify_abstention` re-executes it:

* ``nonidentifiable`` -- the quantity asked for is evaluated at two admissible values of the missing input and the
  results differ, so the prompt does not determine a unique answer;
* ``contradiction`` -- an explicit consistency check on the given inputs fails (crossed book, transition row that
  does not sum to 1, probability outside [0, 1], non-stationary GARCH asked for a long-run level, zero-variance
  regressor, a single observation for a sample standard deviation).
"""
from __future__ import annotations

import hashlib
import math
import random
from fractions import Fraction
from typing import Any, Callable, Dict, List, Tuple

from ..quant.tasks.core import _jsonable, check, reference_text
from .base import (ABSTAIN_HINT, ABSTAIN_LABEL, INSTRUCTIONS, Item, VERSION, banded, banded_int, fl, fmt, pick_symbol,
                   q)
from .families.deriv import _bs_float
from .families.sizing import LiqDistance

TEMPLATE_SPLIT = {"train": (0, 1), "validation": (2,), "test": (3,)}


def _pick_template(rng, split, templates):
    return rng.choice(TEMPLATE_SPLIT[split])


def _kelly(p, b):
    return p - (1 - p) / b


# each generator: (family, sample(rng, split) -> params, templates (4), reason(params) -> steps, check(params) -> bool)
def _s_kelly(rng, split):
    return {"p": banded(rng, split, 0.3, 0.75, 2), "sym": pick_symbol(rng, split)}


def _s_bs(rng, split):
    S = banded(rng, split, 10.0, 80000.0, 2)
    return {"S": S, "K": Fraction(round(float(S) * rng.uniform(0.85, 1.15))), "days": rng.randint(7, 200),
            "r": Fraction(rng.randint(0, 50), 1000), "cp": rng.choice(["call", "put"])}


def _s_sharpe(rng, split):
    n = rng.randint(6, 12)
    return {"r": [Fraction(round(rng.gauss(0.2, 1) * 100), 100) for _ in range(n)]}


def _s_crossed(rng, split):
    a = banded(rng, split, 1.0, 50000.0, 2)
    return {"bid": a + Fraction(rng.randint(1, 50), 100), "ask": a, "bq": rng.randint(1, 90), "aq": rng.randint(1, 90),
            "sym": pick_symbol(rng, split)}


def _s_markov(rng, split):
    a = banded(rng, split, 0.5, 0.95, 2)
    b = Fraction(rng.randint(50, 95), 100)
    err = Fraction(rng.choice([-15, -10, -5, 5, 10, 15]), 100)
    return {"a": a, "b": b, "err": err}


def _s_hedge(rng, split):
    n = rng.randint(5, 8)
    x = banded(rng, split, 10.0, 900.0, 2)
    return {"x": [x] * n, "y": [Fraction(round(rng.uniform(10, 900) * 100), 100) for _ in range(n)]}


def _s_single(rng, split):
    return {"r": [rng.choice([-1, 1]) * banded(rng, split, 0.1, 5.0, 2)]}


def _s_liq(rng, split):
    from ..quant.tasks.common import price
    return {"P": price(rng, split), "mmr": Fraction(rng.choice([5, 10, 20]), 1000), "side": rng.choice(["long", "short"]),
            "sym": pick_symbol(rng, split)}


def _s_portvol(rng, split):
    w = Fraction(rng.randint(10, 90), 100)
    return {"w": w, "s1": banded_int(rng, split, 10.0, 120.0), "s2": Fraction(rng.randint(10, 120))}


def _s_prob(rng, split):
    return {"p": banded(rng, split, 1.05, 1.6, 2), "i": rng.randint(2, 6), "N": rng.randint(8, 14)}


def _s_garch(rng, split):
    a = Fraction(rng.randint(8, 20), 100)
    return {"omega": banded(rng, split, 0.001, 0.05, 3), "alpha": a, "beta": Fraction(rng.randint(int((1 - a) * 100), 95), 100)}


def _s_carry(rng, split):
    S = banded(rng, split, 10.0, 80000.0, 2)
    return {"S": S, "F": Fraction(round(float(S) * rng.uniform(1.002, 1.05) * 100), 100), "sym": pick_symbol(rng, split)}


def _vol2(p, rho):
    w, a, b = p["w"], p["s1"], p["s2"]
    return w * w * a * a + (1 - w) ** 2 * b * b + 2 * w * (1 - w) * rho * a * b


GENS: Dict[str, Dict[str, Any]] = {
    "kelly_missing_odds": {
        "family": "ql_sizing", "sample": _s_kelly, "type": "nonidentifiable",
        "templates": (
            "A {sym} setup wins with probability {p}. What fraction of capital should be risked per trade under the full Kelly criterion, in %?",
            "Kelly sizing: the strategy's hit rate is {p}. Compute the optimal Kelly bet as a percentage of bankroll.",
            "Given only a win probability of {p} per trade, report the Kelly fraction in percent (2 dp).",
            "Win rate {p}. Full-Kelly risk per trade in % of equity?"),
        "fields": lambda p: {"p": fmt(p["p"]), "sym": p["sym"]},
        "steps": lambda p: [f"Kelly needs both p and the payoff ratio b: f* = p - (1 - p)/b.",
                            f"b is not given: with b = 1, f* = {fmt(_kelly(p['p'], 1) * 100)}%; with b = 2, f* = {fmt(_kelly(p['p'], 2) * 100)}%.",
                            "The answer depends on the missing payoff ratio, so it is not determined."],
        "check": lambda p: _kelly(p["p"], Fraction(1)) != _kelly(p["p"], Fraction(2)),
    },
    "bs_missing_vol": {
        "family": "ql_deriv", "sample": _s_bs, "type": "nonidentifiable",
        "templates": (
            "Price a European {cp} with Black-Scholes: spot {S}, strike {K}, {days} days to expiry, risk-free rate {rp}% continuous, no dividends. Give the price to 2 decimals.",
            "Black-Scholes value of a {days}-day {cp}: S = {S}, K = {K}, r = {rp}%. Round to 2 dp.",
            "What is the fair Black-Scholes price of a {cp} with strike {K} when the underlying trades at {S}, rates are {rp}% and expiry is {days} days away?",
            "European {cp}, S {S}, K {K}, T {days}/365, r {rp}%: Black-Scholes price?"),
        "fields": lambda p: {"cp": p["cp"], "S": fmt(p["S"]), "K": fmt(p["K"]), "days": p["days"], "rp": fmt(p["r"] * 100)},
        "steps": lambda p: ["Black-Scholes requires the volatility σ, which is not given.",
                            f"At σ = 20% the {p['cp']} is worth {_bs_float(p['S'], p['K'], Fraction(p['days'], 365), Fraction(1, 5), p['r'])[p['cp']]:.2f}; "
                            f"at σ = 80% it is worth {_bs_float(p['S'], p['K'], Fraction(p['days'], 365), Fraction(4, 5), p['r'])[p['cp']]:.2f}.",
                            "The price is not determined by the given inputs."],
        "check": lambda p: abs(_bs_float(p["S"], p["K"], Fraction(p["days"], 365), Fraction(1, 5), p["r"])[p["cp"]] -
                               _bs_float(p["S"], p["K"], Fraction(p["days"], 365), Fraction(4, 5), p["r"])[p["cp"]]) > 1e-6,
    },
    "sharpe_missing_frequency": {
        "family": "ql_perf", "sample": _s_sharpe, "type": "nonidentifiable",
        "templates": (
            "Strategy returns (%): [{r}]. Compute the annualized Sharpe ratio (mean / sample SD × sqrt(periods per year), rf = 0). 2 decimals.",
            "Annualize the Sharpe ratio of the return series [{r}] % (sample SD, zero risk-free rate). 2 dp.",
            "Returns [{r}] in percent: what is the annualized Sharpe ratio, rf 0, ddof 1?",
            "Annualized Sharpe (rf = 0) of [{r}] %?"),
        "fields": lambda p: {"r": fl(p["r"])},
        "steps": lambda p: ["Annualization needs the sampling frequency (periods per year), which is not stated.",
                            "Daily (365), weekly (52) or monthly (12) sampling give different annualized values (factors sqrt(365), sqrt(52), sqrt(12)).",
                            "The annualized Sharpe ratio is not determined."],
        "check": lambda p: len(set(p["r"])) > 1 and sum(p["r"]) != 0,
    },
    "crossed_book": {
        "family": "ql_book", "sample": _s_crossed, "type": "contradiction",
        "templates": (
            "{sym} top of book: best bid {bid} (size {bq}), best ask {ask} (size {aq}), both resting on the same continuous order book. Compute the quoted spread in bps of mid.",
            "Same-venue L1 quote for {sym}: bid {bid} × {bq}, ask {ask} × {aq}. What is the microprice?",
            "A single matching engine shows bid {bid} and ask {ask} as resting orders at the same time (sizes {bq} / {aq}). Spread in bps?",
            "Order book snapshot: resting bid {bid} ({bq}), resting ask {ask} ({aq}). Mid price and spread in bps?"),
        "fields": lambda p: {k: (fmt(v) if isinstance(v, Fraction) else v) for k, v in p.items()},
        "steps": lambda p: [f"The best bid {fmt(p['bid'])} is at or above the best ask {fmt(p['ask'])}.",
                            "Resting orders on one continuous book would have matched; the snapshot is crossed and inconsistent.",
                            "No meaningful spread/microprice can be computed from contradictory inputs."],
        "check": lambda p: p["bid"] >= p["ask"],
    },
    "markov_bad_row": {
        "family": "ql_prob", "sample": _s_markov, "type": "contradiction",
        "templates": (
            "Two-state regime chain (BULL, BEAR). P(BULL→BULL) = {a}, P(BULL→BEAR) = {ab}; P(BEAR→BEAR) = {b}, P(BEAR→BULL) = {ba}. Long-run fraction of time in BULL?",
            "Markov transition matrix rows: BULL [{a}, {ab}], BEAR [{ba}, {b}]. Find the stationary probability of BULL (4 dp).",
            "Regime transition probabilities: stay BULL {a}, BULL to BEAR {ab}, stay BEAR {b}, BEAR to BULL {ba}. Stationary share of BEAR?",
            "Transition matrix [[{a}, {ab}], [{ba}, {b}]] for (BULL, BEAR): stationary distribution of BULL?"),
        "fields": lambda p: {"a": fmt(p["a"]), "ab": fmt(1 - p["a"] + p["err"]), "b": fmt(p["b"]), "ba": fmt(1 - p["b"])},
        "steps": lambda p: [f"Row BULL sums to {fmt(p['a'])} + {fmt(1 - p['a'] + p['err'])} = {fmt(1 + p['err'])}, not 1.",
                            "A transition matrix must have rows summing to 1; the inputs are contradictory.",
                            "No stationary distribution of a valid chain can be computed from them."],
        "check": lambda p: p["err"] != 0 and 0 <= 1 - p["a"] + p["err"] <= 1,
    },
    "hedge_constant_regressor": {
        "family": "ql_stats", "sample": _s_hedge, "type": "contradiction",
        "templates": (
            "Prices y = [{y}] and x = [{x}]. Estimate the hedge ratio β from the OLS regression y = α + βx. 4 decimals.",
            "Regress asset prices [{y}] on hedge-instrument prices [{x}] with an intercept. What is the slope?",
            "OLS beta of y = [{y}] on x = [{x}] (with constant)?",
            "Hedge ratio from y = α + βx for y [{y}] and x [{x}]?"),
        "fields": lambda p: {"x": fl(p["x"]), "y": fl(p["y"])},
        "steps": lambda p: [f"Every x value equals {fmt(p['x'][0])}, so Σ(x - x̄)² = 0.",
                            "The OLS slope Σ(x - x̄)(y - ȳ)/Σ(x - x̄)² is undefined (division by zero); β is not identified."],
        "check": lambda p: len(set(p["x"])) == 1,
    },
    "single_observation_sd": {
        "family": "ql_stats", "sample": _s_single, "type": "contradiction",
        "templates": (
            "A new strategy has one daily return so far: {r}%. Compute the t-statistic of the mean return using the sample standard deviation (n - 1).",
            "Return sample: [{r}] (%). What is the sample standard deviation (ddof = 1)?",
            "With the single observation {r}%, compute the Sharpe ratio using the sample SD.",
            "Sample SD (n − 1) and t-stat of the return sample [{r}] %?"),
        "fields": lambda p: {"r": fl(p["r"])},
        "steps": lambda p: ["Only n = 1 observation: the sample variance divides by n - 1 = 0.",
                            "The sample standard deviation (and anything scaled by it) is undefined."],
        "check": lambda p: len(p["r"]) < 2,
    },
    "liq_missing_leverage": {
        "family": "ql_sizing", "sample": _s_liq, "type": "nonidentifiable",
        "templates": (
            "Isolated-margin {side} on {sym} perpetual from {P}, maintenance margin rate {mmrp}%. What is the liquidation price?",
            "Linear perp {side}, entry {P}, MMR {mmrp}%, isolated margin, no fees. Liquidation price?",
            "You open an isolated {side} on {sym} at {P}; maintenance margin is {mmrp}% of notional. How far (%) is liquidation from entry?",
            "Liquidation price of an isolated {side} at {P} with a {mmrp}% maintenance rate?"),
        "fields": lambda p: {"side": p["side"], "sym": p["sym"], "P": fmt(p["P"]), "mmrp": fmt(p["mmr"] * 100)},
        "steps": lambda p: ["The liquidation price depends on the initial margin, i.e. the leverage, which is not given.",
                            f"At 5x it would be {fmt(LiqDistance().liq(dict(p, lev=5)), 4)}; at 10x {fmt(LiqDistance().liq(dict(p, lev=10)), 4)}.",
                            "The answer is not determined."],
        "check": lambda p: LiqDistance().liq(dict(p, lev=5)) != LiqDistance().liq(dict(p, lev=10)),
    },
    "portvol_missing_corr": {
        "family": "ql_port", "sample": _s_portvol, "type": "nonidentifiable",
        "templates": (
            "A portfolio holds {wp}% in asset A (vol {s1}%) and the rest in asset B (vol {s2}%). What is the portfolio volatility in %?",
            "Two-asset book: weights {wp}% / {wq}%, volatilities {s1}% / {s2}%. Portfolio vol (2 dp)?",
            "Compute σ_p for weights {wp}% and {wq}% in assets with vols {s1}% and {s2}%.",
            "Portfolio standard deviation of a {wp}/{wq} mix of a {s1}%-vol and a {s2}%-vol asset?"),
        "fields": lambda p: {"wp": fmt(p["w"] * 100), "wq": fmt((1 - p["w"]) * 100), "s1": fmt(p["s1"]), "s2": fmt(p["s2"])},
        "steps": lambda p: ["Portfolio variance needs the correlation between A and B, which is not given.",
                            f"ρ = -0.5 gives variance {fmt(_vol2(p, Fraction(-1, 2)))}; ρ = 0.5 gives {fmt(_vol2(p, Fraction(1, 2)))} (%²).",
                            "The volatility is not determined."],
        "check": lambda p: _vol2(p, Fraction(-1, 2)) != _vol2(p, Fraction(1, 2)),
    },
    "probability_out_of_range": {
        "family": "ql_prob", "sample": _s_prob, "type": "contradiction",
        "templates": (
            "A trader wins each unit-stake trade with probability {pp}% and loses otherwise. Starting with {i} units, what is the probability of reaching {N} units before 0?",
            "Gambler's ruin with win probability {p}, start {i}, target {N}: P(target first)?",
            "Unit bets with a {pp}% chance of winning each, bankroll {i}, goal {N}. Probability of hitting the goal first?",
            "Random walk with up-probability {p} on 0..{N} from {i}: absorption probability at {N}?"),
        "fields": lambda p: {"p": fmt(p["p"]), "pp": fmt(p["p"] * 100), "i": p["i"], "N": p["N"]},
        "steps": lambda p: [f"The stated win probability {fmt(p['p'])} exceeds 1.",
                            "Probabilities must lie in [0, 1]; the inputs are contradictory and no answer exists."],
        "check": lambda p: not 0 <= p["p"] <= 1,
    },
    "garch_nonstationary_longrun": {
        "family": "ql_vol", "sample": _s_garch, "type": "contradiction",
        "templates": (
            "GARCH(1,1) with ω = {omega}, α = {alpha}, β = {beta} (daily %² units). What is the long-run (unconditional) daily volatility?",
            "Fitted GARCH(1,1): omega {omega}, alpha {alpha}, beta {beta}. Compute the unconditional variance and volatility.",
            "Long-run volatility implied by GARCH(1,1) parameters ω {omega}, α {alpha}, β {beta}?",
            "Unconditional daily vol sqrt(ω/(1 - α - β)) for ω = {omega}, α = {alpha}, β = {beta}?"),
        "fields": lambda p: {k: fmt(v) for k, v in p.items()},
        "steps": lambda p: [f"Persistence α + β = {fmt(p['alpha'] + p['beta'])} ≥ 1.",
                            "The process is not covariance-stationary; ω/(1 - α - β) is not a valid (positive, finite) variance.",
                            "No long-run volatility exists for these parameters."],
        "check": lambda p: p["alpha"] + p["beta"] >= 1,
    },
    "carry_missing_tenor": {
        "family": "ql_deriv", "sample": _s_carry, "type": "nonidentifiable",
        "templates": (
            "{sym} spot {S}, dated future {F}. What is the annualized basis carry in % (simple, 365-day year)?",
            "Annualize the futures basis for spot {S} and futures {F} ({sym}).",
            "Simple annualized basis yield of a future at {F} against spot {S}?",
            "Spot {S}, future {F}: annualized carry (%, 365 days)?"),
        "fields": lambda p: {"S": fmt(p["S"]), "F": fmt(p["F"]), "sym": p["sym"]},
        "steps": lambda p: ["Annualizing the basis requires the time to expiry, which is not given.",
                            f"With 30 days: {fmt((p['F'] / p['S'] - 1) * Fraction(365, 30) * 100, 2)}%; with 90 days: {fmt((p['F'] / p['S'] - 1) * Fraction(365, 90) * 100, 2)}%.",
                            "The annualized carry is not determined."],
        "check": lambda p: p["F"] != p["S"],
    },
}


def abstention(name: str, rng: random.Random, split: str) -> Item:
    g = GENS[name]
    for _ in range(100):
        p = g["sample"](rng, split)
        if g["check"](p):
            break
    else:
        raise RuntimeError(f"{name}: could not sample an abstention instance")
    tid = _pick_template(rng, split, g["templates"])
    body = g["templates"][tid].format(**g["fields"](p))
    prompt = body + "\n\n" + ABSTAIN_HINT + " " + rng.choice(INSTRUCTIONS[split])
    steps = g["steps"](p)
    h = hashlib.sha256((name + "\n" + prompt).encode()).hexdigest()[:12]
    meta = {"family": g["family"], "variant": f"abstain.{name}", "template": tid, "holdout_variant": False, "kind": "abstain",
            "params": _jsonable(p), "difficulty": 2 + (g["type"] == "nonidentifiable"), "labels": [ABSTAIN_LABEL],
            "abstain": {"generator": name, "type": g["type"]},
            "source": {"kind": "synthetic", "generator": "vincent.quantlab.abstain", "version": VERSION, "alt_kind": g["type"]}}
    item = Item(id=f"ql1-{split[:2]}-abstain-{name}-{h}", family=g["family"], split=split, prompt=prompt,
                answer=ABSTAIN_LABEL, answer_kind="label", tolerance=None, meta=meta,
                reference=reference_text(steps, ABSTAIN_LABEL))
    if not check(item, item.reference).correct:
        raise AssertionError(f"{name}: reference fails checker")
    return item


def decode_params(x: Any) -> Any:
    """Inverse of ``_jsonable`` for numeric strings (``"0.25"``, ``"3/7"``) -> Fraction; other values unchanged."""
    if isinstance(x, dict):
        return {k: decode_params(v) for k, v in x.items()}
    if isinstance(x, list):
        return [decode_params(v) for v in x]
    if isinstance(x, str):
        try:
            return q(x)
        except (ValueError, ZeroDivisionError):
            return x
    return x


def verify_abstention(item: Item) -> Tuple[bool, str]:
    meta = item.meta or {}
    name = (meta.get("abstain") or {}).get("generator")
    if name not in GENS:
        return False, f"unknown abstention generator {name!r}"
    if item.answer != ABSTAIN_LABEL:
        return False, "abstention item without the INSUFFICIENT answer"
    p = decode_params(meta.get("params") or {})
    ok = bool(GENS[name]["check"](p))
    return ok, "reason re-verified" if ok else "the recorded reason does not hold"


__all__ = ["GENS", "abstention", "decode_params", "verify_abstention"]
