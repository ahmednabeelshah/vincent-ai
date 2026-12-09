"""Multi-step physics / chemistry with units (exact Fraction construction, numeric reply check).

Problems are built backwards so the answer is rational; quantities are given in mixed units (km/h, g, mL, kPa, °C,
kΩ ...) and the answer is requested in a named unit. The reply verifier (``numeric``) accepts the number in that unit
to 5 significant figures (relative tolerance 1e-4); the oracle (:mod:`.oracles` ``sci``) recomputes in float SI from the
raw givens with its own formulas and must agree with the exact gold to 1e-9.
"""
from __future__ import annotations

import random
from fractions import Fraction as Fr
from typing import Any, Dict, List

from .common import distract, fr, person, pick

FMT = (" Give the numerical value in {unit}, exact or to at least 5 significant figures. End your reply with one line "
       "'Final answer: <number> {unit}'.")


def _view(name, structure, prompt, steps, gold, unit, givens, nsteps, rng, variant):
    if variant == "distractor":
        prompt = distract(rng, prompt)
    g = float(gold)
    return {"template": f"sci.{name}", "structure": structure, "prompt": prompt + FMT.format(unit=unit),
            "reference": "\n".join(steps) + f"\nFinal answer: {_num(gold)} {unit}",
            "verifier": {"kind": "numeric", "answer": fr(gold), "unit": unit, "rel_tol": 1e-4},
            "cost": nsteps, "cost_measure": "solution steps", "oracle": {"fn": "sci", "args": [name, givens, g]}}


def _num(x: Fr) -> str:
    if x.denominator == 1:
        return str(x.numerator)
    d = x.denominator
    while d % 2 == 0:
        d //= 2
    while d % 5 == 0:
        d //= 5
    return (f"{float(x):.10g}" if d == 1 else f"{float(x):.8g}")


G = Fr(49, 5)   # 9.8 m/s^2


def physics(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    kind = pick(rng, ["projectile", "incline", "circuit", "two_stage", "skid", "collision", "calorimetry"])
    tid = rng.randrange(2)
    if kind == "projectile":
        t = Fr(rng.randint(2, 12), 4)
        h = G * t * t / 2
        vkmh = 18 * rng.randint(1, 8)
        v = Fr(vkmh) * 1000 / 3600
        unit = pick(rng, ["m", "cm"])
        d = v * t * (100 if unit == "cm" else 1)
        prompt = [f"A ball rolls off a horizontal table top {_num(h)} m above the floor with speed {vkmh} km/h. Take g = 9.8 m/s² and ignore air resistance. "
                  f"How far from the table edge (horizontally) does it land?",
                  f"A package is released from a plane flying horizontally at {vkmh} km/h at altitude {_num(h)} m (g = 9.8 m/s², no drag). "
                  f"What horizontal distance does it travel before hitting the ground?"][tid]
        steps = [f"Fall time: t = √(2h/g) = √(2·{_num(h)}/9.8) = {_num(t)} s.", f"Speed: {vkmh} km/h = {_num(v)} m/s.",
                 f"Distance = v·t = {_num(v * t)} m = {_num(d)} {unit}."]
        return _view("projectile", f"projectile:{unit}", prompt, steps, d, unit, {"h": float(h), "vkmh": vkmh, "unit": unit}, 3, rng, variant)
    if kind == "incline":
        sin, cos = pick(rng, [(Fr(3, 5), Fr(4, 5)), (Fr(5, 13), Fr(12, 13)), (Fr(4, 5), Fr(3, 5))])
        while True:
            mu = Fr(rng.randint(0, 6), 20)
            if sin - mu * cos > 0:
                break
        t = rng.randint(1, 4 + lvl)
        a = G * (sin - mu * cos)
        d = a * t * t / 2
        prompt = [f"A block starts from rest on a ramp inclined so that sin θ = {fr(sin)} and cos θ = {fr(cos)}. The coefficient of kinetic friction is {fr(mu)} "
                  f"and g = 9.8 m/s². How far along the ramp does it slide in {t} s?",
                  f"On an incline with sin θ = {fr(sin)}, cos θ = {fr(cos)}, a crate is released from rest; μ_k = {fr(mu)}, g = 9.8 m/s². Find the distance covered after {t} s."][tid]
        steps = [f"a = g(sin θ - μ cos θ) = 9.8·({fr(sin)} - {fr(mu)}·{fr(cos)}) = {_num(a)} m/s².", f"d = a t²/2 = {_num(d)} m."]
        return _view("incline", f"incline:{'friction' if mu else 'frictionless'}", prompt, steps, d, "m",
                     {"sin": float(sin), "cos": float(cos), "mu": float(mu), "t": t}, 2, rng, variant)
    if kind == "circuit":
        V = rng.choice([6, 9, 12, 24])
        R1, R2, R3 = (rng.choice([100, 220, 330, 470, 1000, 1500, 2200]) for _ in range(3))
        Rp = Fr(R2 * R3, R2 + R3)
        I = Fr(V) / (R1 + Rp)
        what = pick(rng, ["i2", "p1"])
        if what == "i2":
            ans, unit = I * Rp / R2 * 1000, "mA"
            q = "the current through R2"
        else:
            ans, unit = I * I * R1 * 1000, "mW"
            q = "the power dissipated in R1"
        r = lambda x: f"{x // 1000}.{x % 1000 // 100} kΩ" if x >= 1000 else f"{x} Ω"  # noqa: E731
        prompt = (f"An ideal {V} V battery drives R1 = {r(R1)} in series with the parallel pair R2 = {r(R2)} and R3 = {r(R3)}. "
                  f"Find {q}.")
        steps = [f"R2 ∥ R3 = {_num(Rp)} Ω, total R = {_num(R1 + Rp)} Ω.", f"I = {V}/{_num(R1 + Rp)} = {_num(I)} A.",
                 (f"V across pair = {_num(I * Rp)} V, I2 = {_num(I * Rp / R2)} A = {_num(ans)} mA." if what == "i2"
                  else f"P1 = I²R1 = {_num(ans / 1000)} W = {_num(ans)} mW.")]
        return _view("circuit", f"circuit:{what}", prompt, steps, ans, unit, {"V": V, "R": [R1, R2, R3], "what": what}, 3, rng, variant)
    if kind == "two_stage":
        a1, t1 = Fr(rng.randint(1, 6)), rng.randint(2, 10)
        a2 = Fr(rng.randint(1, 8))
        v = a1 * t1
        d = a1 * t1 * t1 / 2 + v * v / (2 * a2)
        unit = pick(rng, ["m", "km"])
        ans = d / (1000 if unit == "km" else 1)
        prompt = [f"A car starts from rest, accelerates uniformly at {a1} m/s² for {t1} s, then brakes at a constant {a2} m/s² until it stops. "
                  f"What total distance does it cover?",
                  f"{person(rng)} cycles from rest with acceleration {a1} m/s² for {t1} s and then decelerates at {a2} m/s² to a stop. Total distance?"][tid]
        steps = [f"Top speed v = {a1}·{t1} = {_num(v)} m/s; phase 1 distance = {_num(a1 * t1 * t1 / 2)} m.",
                 f"Braking distance = v²/(2·{a2}) = {_num(v * v / (2 * a2))} m.", f"Total = {_num(d)} m = {_num(ans)} {unit}."]
        return _view("two_stage", f"two_stage:{unit}", prompt, steps, ans, unit, {"a1": float(a1), "t1": t1, "a2": float(a2), "unit": unit}, 3, rng, variant)
    if kind == "skid":
        vkmh = 18 * rng.randint(2, 8)
        mu = Fr(rng.randint(2, 9), 10)
        v = Fr(vkmh) * 1000 / 3600
        d = v * v / (2 * mu * G)
        prompt = (f"A car moving at {vkmh} km/h locks its brakes and skids to a stop on a level road with coefficient of kinetic friction {fr(mu)} "
                  f"(g = 9.8 m/s²). How long is the skid?")
        steps = [f"v = {_num(v)} m/s; deceleration = μg = {_num(mu * G)} m/s².", f"d = v²/(2μg) = {_num(d)} m."]
        return _view("skid", "skid", prompt, steps, d, "m", {"vkmh": vkmh, "mu": float(mu)}, 2, rng, variant)
    if kind == "collision":
        m1, m2 = rng.randint(1, 9), rng.randint(1, 9)
        v1, v2 = rng.randint(1, 12), rng.randint(-8, 6)
        vf = Fr(m1 * v1 + m2 * v2, m1 + m2)
        what = pick(rng, ["vf", "loss"])
        loss = Fr(m1 * v1 * v1 + m2 * v2 * v2, 2) - (m1 + m2) * vf * vf / 2
        ans, unit = (vf, "m/s") if what == "vf" else (loss, "J")
        prompt = (f"A {m1} kg cart moving at {v1} m/s collides with a {m2} kg cart moving at {v2} m/s along the same line "
                  f"(negative means opposite direction). They stick together. "
                  + ("What is their common velocity afterwards?" if what == "vf" else "How much kinetic energy is lost in the collision?"))
        steps = [f"Momentum: ({m1}·{v1} + {m2}·{v2}) / {m1 + m2} = {_num(vf)} m/s."] + \
                ([] if what == "vf" else [f"KE before = {_num(Fr(m1 * v1 * v1 + m2 * v2 * v2, 2))} J, after = {_num((m1 + m2) * vf * vf / 2)} J, loss = {_num(loss)} J."])
        return _view("collision", f"collision:{what}", prompt, steps, ans, unit, {"m": [m1, m2], "v": [v1, v2], "what": what}, 1 + (what == "loss"), rng, variant)
    # calorimetry with ice
    mi = rng.randint(1, 6) * 10
    mw = rng.randint(mi // 10 + 3, 40) * 10
    Tw = rng.randint(40, 90)
    c, L = Fr(418, 100), Fr(334)
    if mw * c * Tw <= mi * L:
        mw = int(mi * L / (c * Tw)) + 50
    Tf = (mw * c * Tw - mi * L) / ((mw + mi) * c)
    prompt = (f"{mi} g of ice at 0 °C is dropped into {mw} g of water at {Tw} °C in an insulated cup. Take the latent heat of fusion as 334 J/g "
              f"and the specific heat of water as 4.18 J/(g·°C). All the ice melts. What is the final temperature?")
    steps = [f"Heat to melt ice: {mi}·334 = {mi * 334} J.", f"Energy balance: {mw}·4.18·({Tw} - T) = {mi * 334} + {mi}·4.18·T.",
             f"T = {_num(Tf)} °C."]
    return _view("calorimetry", "calorimetry:ice", prompt, steps, Tf, "°C", {"mi": mi, "mw": mw, "Tw": Tw}, 3, rng, variant)


MASS = {"H": 1, "C": 12, "N": 14, "O": 16, "Na": 23, "Mg": 24, "S": 32, "Cl": Fr(71, 2), "Ca": 40, "Fe": 56}
REACTIONS = [  # (reactants, products) with (coef, formula as dict)
    ("2 H2 + O2 -> 2 H2O", [(2, {"H": 2}), (1, {"O": 2})], [(2, {"H": 2, "O": 1})]),
    ("N2 + 3 H2 -> 2 NH3", [(1, {"N": 2}), (3, {"H": 2})], [(2, {"N": 1, "H": 3})]),
    ("CH4 + 2 O2 -> CO2 + 2 H2O", [(1, {"C": 1, "H": 4}), (2, {"O": 2})], [(1, {"C": 1, "O": 2}), (2, {"H": 2, "O": 1})]),
    ("2 Mg + O2 -> 2 MgO", [(2, {"Mg": 1}), (1, {"O": 2})], [(2, {"Mg": 1, "O": 1})]),
    ("Fe + S -> FeS", [(1, {"Fe": 1}), (1, {"S": 1})], [(1, {"Fe": 1, "S": 1})]),
    ("2 Na + Cl2 -> 2 NaCl", [(2, {"Na": 1}), (1, {"Cl": 2})], [(2, {"Na": 1, "Cl": 1})]),
    ("Ca + 2 H2O -> Ca(OH)2 + H2", [(1, {"Ca": 1}), (2, {"H": 2, "O": 1})], [(1, {"Ca": 1, "O": 2, "H": 2}), (1, {"H": 2})]),
]


def _mm(f):
    return sum(MASS[e] * n for e, n in f.items())


def _fmt(f):
    return "".join(e + (str(n) if n > 1 else "") for e, n in f.items())


def chemistry(rng: random.Random, lvl: int, variant: str) -> Dict[str, Any]:
    kind = pick(rng, ["limiting", "gas", "dilution"])
    masses = "Use atomic masses H = 1, C = 12, N = 14, O = 16, Na = 23, Mg = 24, S = 32, Cl = 35.5, Ca = 40, Fe = 56."
    if kind == "limiting":
        ri = rng.randrange(len(REACTIONS))
        eq, reac, prod = REACTIONS[ri]
        grams = [Fr(rng.randint(1, 40) * (1 + lvl)) for _ in reac]
        moles = [g / _mm(f) for g, (_, f) in zip(grams, reac)]
        ext = [m / c for m, (c, _) in zip(moles, reac)]
        lim = min(range(len(reac)), key=lambda i: ext[i])
        pi = rng.randrange(len(prod))
        pc, pf = prod[pi]
        unit = pick(rng, ["g", "mg"])
        ans = ext[lim] * pc * _mm(pf) * (1000 if unit == "mg" else 1)
        given = " and ".join(f"{_num(g)} g of {_fmt(f)}" for g, (_, f) in zip(grams, reac))
        prompt = f"For the reaction {eq}, {given} react completely as far as possible. {masses} What mass of {_fmt(pf)} is produced?"
        steps = [", ".join(f"n({_fmt(f)}) = {_num(m)} mol" for m, (_, f) in zip(moles, reac)) + ".",
                 f"Limiting reagent: {_fmt(reac[lim][1])} (reaction extent {_num(ext[lim])} mol).",
                 f"m({_fmt(pf)}) = {pc}·{_num(ext[lim])}·{_num(Fr(_mm(pf)))} = {_num(ans)} {unit}."]
        return _view("limiting", f"limiting:r{ri}:{unit}", prompt, steps, ans, unit,
                     {"reaction": ri, "grams": [float(g) for g in grams], "product": pi, "unit": unit}, 3, rng, variant)
    if kind == "gas":
        P1 = rng.choice([100, 101, 150, 200, 250])
        V1, V2 = rng.randint(1, 20), rng.randint(1, 20)
        T1, T2 = rng.randint(0, 80), rng.randint(-20, 150)
        v2unit = pick(rng, ["L", "mL"])
        ans = Fr(P1) * V1 * (T2 + Fr(27315, 100)) / ((T1 + Fr(27315, 100)) * V2)
        v2txt = f"{V2} L" if v2unit == "L" else f"{V2 * 1000} mL"
        prompt = (f"A fixed amount of ideal gas occupies {V1} L at {P1} kPa and {T1} °C. It is moved to a {v2txt} container and brought to {T2} °C. "
                  f"Using T(K) = T(°C) + 273.15, what is the new pressure?")
        steps = [f"Combined gas law: P2 = P1·V1·T2/(T1·V2) with T in kelvin and V2 = {V2} L.", f"P2 = {_num(ans)} kPa."]
        return _view("gas", f"gas:{v2unit}", prompt, steps, ans, "kPa", {"P1": P1, "V1": V1, "V2": V2, "T1": T1, "T2": T2}, 2, rng, variant)
    V1, V2 = rng.randint(1, 30) * 10, rng.randint(1, 30) * 10
    c1, c2 = Fr(rng.randint(1, 20), 10), Fr(rng.randint(1, 20), 10)
    V3 = V1 + V2 + rng.randint(0, 20) * 10
    ans = (c1 * V1 + c2 * V2) / V3 * 1000
    prompt = (f"{V1} mL of {_num(c1)} M NaCl solution is mixed with {V2} mL of {_num(c2)} M NaCl solution, and water is added to a total volume "
              f"of {V3} mL. What is the final NaCl concentration?")
    steps = [f"Moles NaCl = {_num(c1)}·{V1 / 1000} + {_num(c2)}·{V2 / 1000} = {_num((c1 * V1 + c2 * V2) / 1000)} mol.",
             f"c = n / {V3 / 1000} L = {_num(ans / 1000)} M = {_num(ans)} mM."]
    return _view("dilution", "dilution:mM", prompt, steps, ans, "mM", {"V": [V1, V2, V3], "c": [float(c1), float(c2)]}, 2, rng, variant)
