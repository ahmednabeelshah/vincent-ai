"""Sizing and leverage: binary Kelly (full / fractional), continuous Kelly leverage, volatility-targeted notional,
liquidation distance of an isolated linear perpetual, effective leverage after a price move (held out).

All answers are exact rationals. Independent solvers: expected-log-growth stationarity check (Kelly), root of the
linear equity-minus-maintenance function found from two evaluations (liquidation), direct re-derivation from
position quantities (vol target, leverage).
"""
from __future__ import annotations

from fractions import Fraction

from ..base import QLFamily, QLVariant, band_split, banded, banded_int, fmt, numsol, pick_symbol, show, split_int


class KellyBinary(QLVariant):
    name = "size.kelly_binary"
    alt_kind = "exact-growth-derivative"
    cf_keys = ("p", "b")
    templates = (
        "A setup wins with probability {p}; a win pays {b} times the amount risked and a loss costs the full amount risked. What fraction of capital should be risked per trade under {kname}? Answer in % of capital, 2 decimals (negative means the edge is negative).",
        "Kelly sizing for a binary bet: P(win) = {p}, net odds b = {b} (win b per 1 staked, lose the stake otherwise). Compute {kname} as a percentage of bankroll (2 dp).",
        "Your trade hits its target with probability {p} for a reward-to-risk ratio of {b}:1, otherwise it is stopped out for -1R. Optimal risk per trade by {kname}, in %, rounded to 2 decimals?",
        "Using f* = p - (1 - p)/b, size a bet with p = {p}, b = {b}. Report {kname} in percent of equity, 2 dp.",
    )
    KN = {Fraction(1): "the full Kelly criterion", Fraction(1, 2): "half Kelly (0.5 × the Kelly fraction)",
          Fraction(1, 4): "quarter Kelly (0.25 × the Kelly fraction)"}

    def band_params(self):
        return {"b": (0.3, 5.0)}

    def sample(self, rng, split):
        return {"p": Fraction(rng.randint(25, 75), 100), "b": banded(rng, split, 0.3, 5.0, 2),
                "k": rng.choice([Fraction(1), Fraction(1), Fraction(1, 2), Fraction(1, 4)])}

    def valid(self, p):
        return 0 < p["p"] < 1 and p["b"] > 0 and band_split(p["b"], 0.3, 5.0) is not None

    def fields(self, p):
        return {"p": fmt(p["p"]), "b": fmt(p["b"]), "kname": self.KN[p["k"]]}

    def solve(self, p):
        pr, b, k = p["p"], p["b"], p["k"]
        f = pr - (1 - pr) / b
        v = k * f * 100
        steps = [f"Kelly f* = p - q/b = {fmt(pr)} - {fmt(1 - pr)}/{fmt(b)} = {show(f)}."]
        if k != 1:
            steps.append(f"Scaled by {fmt(k)}: {show(k * f)}.")
        steps.append(f"As % of capital: {show(v)}%.")
        return numsol(v, 2, steps, unit="%", difficulty=1 + (k != 1) + (f < 0), signature=(int(f > 0), str(k)))

    def accept(self, p, sol):
        return p["p"] - (1 - p["p"]) / p["b"] != 0

    def alt(self, p):
        # f maximizes g(f) = p ln(1 + b f) + q ln(1 - f): g'(f) = p b/(1 + b f) - q/(1 - f) = 0, solved as a linear eq.
        pr, b = p["p"], p["b"]
        # p b (1 - f) = q (1 + b f)  ->  f (p b + q b) = p b - q
        return p["k"] * (pr * b - (1 - pr)) / (pr * b + (1 - pr) * b) * 100

    def neg(self, p, sol):
        pr, b, k = p["p"], p["b"], p["k"]
        f = pr - (1 - pr) / b
        out = {"UNIT_SCALE": (k * f, "Reported the fraction itself as a percentage."),
               "MISSING_TERM": (k * (pr * b - (1 - pr)) * 100, "f = p b - q (division by b omitted).")}
        if k != 1:
            out["WRONG_FORMULA"] = (f * 100, "Fractional multiplier not applied.")
        return out


class KellyContinuous(QLVariant):
    name = "size.kelly_continuous"
    alt_kind = "exact-growth-derivative"
    cf_keys = ("mu", "sig")
    templates = (
        "A strategy has expected annual excess return {mu}% and annual volatility {sig}%. Under the continuous-time Kelly rule (leverage = μ / σ²), what leverage maximizes long-run growth? 2 decimals.",
        "Growth-optimal leverage for log utility: μ = {mu}% excess return per year, σ = {sig}% per year. Compute f* = μ/σ² (as a multiple of equity, 2 dp).",
        "Continuous Kelly: excess drift {mu}%/yr, volatility {sig}%/yr. Optimal exposure in multiples of capital? Round to 2 decimals.",
        "With annualized excess return {mu}% and vol {sig}%, what is the Kelly-optimal leverage μ/σ²? 2 dp.",
    )

    def band_params(self):
        return {"sig": (5.0, 150.0)}

    def sample(self, rng, split):
        return {"mu": Fraction(rng.randint(-10, 60)), "sig": banded_int(rng, split, 5.0, 150.0)}

    def valid(self, p):
        return p["sig"] > 0 and p["mu"] != 0 and band_split(p["sig"], 5.0, 150.0) is not None

    def fields(self, p):
        return {"mu": fmt(p["mu"]), "sig": fmt(p["sig"])}

    def solve(self, p):
        mu, s = p["mu"] / 100, p["sig"] / 100
        v = mu / (s * s)
        steps = [f"μ = {fmt(mu)}, σ = {fmt(s)}, σ² = {fmt(s * s)} (decimals, not percent).", f"f* = μ/σ² = {show(v)}."]
        return numsol(v, 2, steps, unit="x", difficulty=2, signature=(int(v > 1),))

    def alt(self, p):
        # growth g(f) = f μ - f² σ²/2 is quadratic; its vertex from g(1) and g(-1): g(1) - g(-1) = 2 μ, g(1) + g(-1) = -σ²
        mu, s = p["mu"] / 100, p["sig"] / 100
        g = lambda f: f * mu - f * f * s * s / 2
        return (g(1) - g(-1)) / 2 / (-(g(1) + g(-1)))

    def neg(self, p, sol):
        mu, s = p["mu"] / 100, p["sig"] / 100
        return {"MISSING_TERM": (mu / s, "f = μ/σ (volatility not squared)."),
                "UNIT_SCALE": (p["mu"] / p["sig"] ** 2, "μ and σ plugged in as percentages (40/50²).")}


class VolTarget(QLVariant):
    name = "size.vol_target"
    nonneg = True
    alt_kind = "exact-requantified"
    cf_keys = ("target", "vol")
    templates = (
        "Account equity {eq} USDT. You target {target}% annualized portfolio volatility from a single {sym} position whose volatility is {vol}% {vunit}. What notional should you hold (USDT, 2 decimals)? Use a 365-day year for any annualization.",
        "Volatility targeting: equity {eq} USDT, target vol {target}% per year, instrument vol {vol}% {vunit} (365 days/year). Position notional = equity × target / annualized instrument vol. 2 dp.",
        "Size {sym} so the position runs at {target}% annual vol on {eq} USDT of capital; the coin's volatility is {vol}% {vunit}. Notional in USDT (2 decimals, sqrt-time annualization with 365 days)?",
        "Vol-targeted exposure: E = {eq} USDT, σ_target = {target}%/yr, σ_asset = {vol}% {vunit}. Required notional (USDT, 2 dp; annualize with sqrt(365) if needed)?",
    )

    def band_params(self):
        return {"eq": (1000.0, 5000000.0)}

    def sample(self, rng, split):
        daily = rng.random() < 0.4
        vol = Fraction(round(rng.uniform(1, 6) * 100), 100) if daily else Fraction(rng.randint(20, 150))
        return {"eq": banded(rng, split, 1000.0, 5000000.0, 2), "target": Fraction(rng.choice([5, 8, 10, 12, 15, 20, 25, 30])),
                "vol": vol, "daily": daily, "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["vol"] > 0 and p["target"] > 0 and band_split(p["eq"], 1000.0, 5000000.0) is not None

    def fields(self, p):
        return {"eq": fmt(p["eq"]), "target": fmt(p["target"]), "vol": fmt(p["vol"]),
                "vunit": "per day" if p["daily"] else "per year", "sym": p["sym"]}

    def solve(self, p):
        from ..base import fsqrt
        if p["daily"]:
            ann = p["vol"] * fsqrt(Fraction(365))
            n = p["eq"] * p["target"] / ann
            steps = [f"Annualize the asset vol: {fmt(p['vol'])}% × sqrt(365) = {show(ann)}%.",
                     f"Notional = {fmt(p['eq'])} × {fmt(p['target'])} / {show(ann)} = {show(n)} USDT."]
            return numsol(n, 2, steps, irrational=True, unit="USDT", difficulty=3, signature=("daily",))
        n = p["eq"] * p["target"] / p["vol"]
        steps = [f"Leverage = target / asset vol = {fmt(p['target'])}/{fmt(p['vol'])} = {show(p['target'] / p['vol'])}.",
                 f"Notional = {fmt(p['eq'])} × {show(p['target'] / p['vol'])} = {show(n)} USDT."]
        return numsol(n, 2, steps, unit="USDT", difficulty=2, signature=("annual",))

    def alt(self, p):
        import math
        if p["daily"]:
            return float(p["eq"]) * float(p["target"]) / (float(p["vol"]) * math.sqrt(365))
        return (p["target"] / 100) * p["eq"] / (p["vol"] / 100)

    def neg(self, p, sol):
        out = {"INVERTED_RATIO": (p["eq"] * p["vol"] / p["target"], "Notional = equity × asset vol / target vol.")}
        if p["daily"]:
            out["ANNUALIZATION_ERROR"] = (p["eq"] * p["target"] / p["vol"], "Daily asset vol compared directly with the annual target.")
        return out


class LiqDistance(QLVariant):
    name = "size.liq_distance"
    nonneg = True
    alt_kind = "exact-two-point-root"
    cf_keys = ("lev", "mmr")
    templates = (
        "Isolated-margin {side} on a linear USDT perpetual: entry {P}, leverage {lev}x (initial margin = notional/leverage), maintenance margin rate {mmrp}% of the position's notional at the mark price. Ignoring fees and funding, liquidation occurs when margin + unrealized PnL = maintenance margin. {ask}",
        "{sym} {side}, entry price {P}, {lev}x isolated, MMR {mmrp}% (applied to notional at the liquidation price). No fees/funding. {ask}",
        "You open a {lev}x isolated {side} on {sym} at {P}. Maintenance margin is {mmrp}% of current notional; equity = initial margin + unrealized PnL. {ask}",
        "Linear perp, isolated margin: {side} from {P} at {lev}x leverage, maintenance rate {mmrp}%. Liquidation when equity hits maintenance (no fees). {ask}",
    )
    ASK = {"price": "What is the liquidation price? Round to {pl} decimals.",
           "dist": "How far is liquidation from entry, as a % of the entry price? 2 decimals."}

    def band_params(self):
        return {"P": (0.05, 120000.0)}

    def sample(self, rng, split):
        from ...quant.tasks.common import price
        return {"P": price(rng, split), "lev": rng.choice([2, 3, 5, 8, 10, 12, 15, 20, 25, 50]),
                "mmr": Fraction(rng.choice([4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50]), 1000),
                "side": rng.choice(["long", "short"]), "ask": rng.choice(["price", "dist"]), "sym": pick_symbol(rng, split)}

    def valid(self, p):
        return p["lev"] >= 1 and 0 < p["mmr"] < Fraction(1, p["lev"]) and p["P"] > 0

    def fields(self, p):
        from ...quant.tasks.common import price_places
        return {"side": p["side"], "P": fmt(p["P"]), "lev": p["lev"], "mmrp": fmt(p["mmr"] * 100), "sym": p["sym"],
                "ask": self.ASK[p["ask"]].format(pl=price_places(float(p["P"])) + 2)}

    def liq(self, p, mmr=None):
        P, L = p["P"], Fraction(p["lev"])
        m = p["mmr"] if mmr is None else mmr
        return P * (1 - 1 / L) / (1 - m) if p["side"] == "long" else P * (1 + 1 / L) / (1 + m)

    def solve(self, p):
        from ...quant.tasks.common import price_places
        P, L, m = p["P"], p["lev"], p["mmr"]
        pl = self.liq(p)
        if p["side"] == "long":
            steps = ["Per unit: margin P/L, PnL (Pl - P), maintenance m Pl.",
                     f"P/L + Pl - P = m Pl → Pl = P(1 - 1/L)/(1 - m) = {fmt(P)} × {show(1 - Fraction(1, L))} / {fmt(1 - m)} = {show(pl)}."]
        else:
            steps = ["Per unit: margin P/L, PnL (P - Pl), maintenance m Pl.",
                     f"P/L + P - Pl = m Pl → Pl = P(1 + 1/L)/(1 + m) = {fmt(P)} × {show(1 + Fraction(1, L))} / {fmt(1 + m)} = {show(pl)}."]
        if p["ask"] == "price":
            return numsol(pl, price_places(float(P)) + 2, steps, unit="USDT", difficulty=3, signature=(p["side"], "price"))
        d = abs(pl - P) / P * 100
        steps.append(f"Distance = |{show(pl)} - {fmt(P)}| / {fmt(P)} = {show(d)}%.")
        return numsol(d, 2, steps, unit="%", difficulty=4, signature=(p["side"], "dist"))

    def alt(self, p):
        P, L, m = p["P"], Fraction(p["lev"]), p["mmr"]
        s = 1 if p["side"] == "long" else -1
        h = lambda x: P / L + s * (x - P) - m * x          # linear in x: equity minus maintenance per unit
        x0, x1 = Fraction(0), P
        root = x0 - h(x0) * (x1 - x0) / (h(x1) - h(x0))
        return root if p["ask"] == "price" else abs(root - P) / P * 100

    def neg(self, p, sol):
        P = p["P"]
        nomm = self.liq(p, Fraction(0))
        if p["ask"] == "price":
            other = dict(p, side="short" if p["side"] == "long" else "long")
            return {"MISSING_TERM": (nomm, "Maintenance margin ignored: Pl = P(1 ∓ 1/L)."),
                    "SIGN_ERROR": (self.liq(other), "Used the formula for the opposite side.")}
        return {"MISSING_TERM": (abs(nomm - P) / P * 100, "Distance taken as 1/L (maintenance margin ignored)."),
                "UNIT_SCALE": (abs(self.liq(p) - P) / P, "Reported the distance as a fraction, not %.")}


class LeverageAfterMove(QLVariant):
    name = "size.leverage_after_move"
    nonneg = True
    holdout = True
    alt_kind = "exact-requantified"
    templates = (
        "You hold a {side} of {qty} {base} entered at {P} with {eq} USDT of equity (no other positions). The price moves to {P2}. What is the effective leverage (position notional at the new price / new equity)? 2 decimals.",
        "Account: equity {eq} USDT, {side} {qty} {base} from {P}. After a move to {P2}, compute notional/equity (fees and funding ignored), 2 dp.",
        "Effective leverage after a price change: {side} {qty} {base}, entry {P}, starting equity {eq} USDT, new mark {P2}. Round to 2 decimals.",
    )

    def sample(self, rng, split):
        from ...quant.tasks.common import price, qty_for, move
        P = price(rng, split)
        qty = qty_for(rng, P, 2000, 200000)
        lev = rng.uniform(1.5, 8)
        eq = Fraction(round(float(qty * P) / lev * 100), 100)
        side = rng.choice(["long", "short"])
        return {"P": P, "qty": qty, "eq": eq, "side": side, "P2": move(rng, P, 0.5, 8, rng.choice([1, -1])),
                "sym": pick_symbol(rng, split)}

    def valid(self, p):
        s = 1 if p["side"] == "long" else -1
        return p["eq"] + s * p["qty"] * (p["P2"] - p["P"]) > 0

    def fields(self, p):
        return {"side": p["side"], "qty": fmt(p["qty"]), "base": p["sym"][:-4], "P": fmt(p["P"]), "P2": fmt(p["P2"]),
                "eq": fmt(p["eq"])}

    def solve(self, p):
        s = 1 if p["side"] == "long" else -1
        pnl = s * p["qty"] * (p["P2"] - p["P"])
        eq2 = p["eq"] + pnl
        v = p["qty"] * p["P2"] / eq2
        steps = [f"PnL = {'+' if s > 0 else '-'}{fmt(p['qty'])} × ({fmt(p['P2'])} - {fmt(p['P'])}) = {fmt(pnl)} USDT.",
                 f"New equity = {fmt(p['eq'])} + ({fmt(pnl)}) = {fmt(eq2)}.",
                 f"Notional = {fmt(p['qty'])} × {fmt(p['P2'])} = {fmt(p['qty'] * p['P2'])}; leverage = {show(v)}."]
        return numsol(v, 2, steps, unit="x", difficulty=3)

    def alt(self, p):
        s = 1 if p["side"] == "long" else -1
        lev0 = p["qty"] * p["P"] / p["eq"]
        ret = p["P2"] / p["P"] - 1
        return lev0 * (1 + ret) / (1 + s * lev0 * ret)

    def neg(self, p, sol):
        s = 1 if p["side"] == "long" else -1
        return {"MISSING_TERM": (p["qty"] * p["P2"] / p["eq"], "Equity not updated for the PnL."),
                "SIGN_ERROR": (p["qty"] * p["P2"] / (p["eq"] - s * p["qty"] * (p["P2"] - p["P"])), "PnL applied with the wrong sign.")}


class Sizing(QLFamily):
    name = "ql_sizing"
    description = "sizing and leverage"
    variants = (KellyBinary(), KellyContinuous(), VolTarget(), LiqDistance(), LeverageAfterMove())
