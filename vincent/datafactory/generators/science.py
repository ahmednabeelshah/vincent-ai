"""Scientific reasoning: unit conversion, physics formulas with mixed units, chemistry stoichiometry.

All quantities are exact ``Fraction``s (unit factors are exact SI definitions, e.g. 1 mile = 1609.344 m, 1 cal = 4.184 J;
molar masses are given in the prompt and treated as exact decimals), and inputs are drawn so that answers are
terminating decimals. The spec records the structured problem (units, formula id, reaction, masses); the checker
re-derives the answer with its own unit/dimension table and balances the reaction itself (sympy nullspace).
"""
from __future__ import annotations

import random
from fractions import Fraction as F
from typing import Any, Dict, List, Tuple

from .base import boxed, fmt_num, is_terminating, pick

# unit -> (factor to SI, dimension (L, M, T, I))
UNITS: Dict[str, Tuple[F, Tuple[int, int, int, int]]] = {
    "m": (F(1), (1, 0, 0, 0)), "km": (F(1000), (1, 0, 0, 0)), "cm": (F(1, 100), (1, 0, 0, 0)), "mm": (F(1, 1000), (1, 0, 0, 0)),
    "mi": (F("1609.344"), (1, 0, 0, 0)), "ft": (F("0.3048"), (1, 0, 0, 0)), "in": (F("0.0254"), (1, 0, 0, 0)),
    "kg": (F(1), (0, 1, 0, 0)), "g": (F(1, 1000), (0, 1, 0, 0)), "lb": (F("0.45359237"), (0, 1, 0, 0)), "t": (F(1000), (0, 1, 0, 0)),
    "s": (F(1), (0, 0, 1, 0)), "min": (F(60), (0, 0, 1, 0)), "h": (F(3600), (0, 0, 1, 0)), "ms": (F(1, 1000), (0, 0, 1, 0)),
    "m/s": (F(1), (1, 0, -1, 0)), "km/h": (F(1000, 3600), (1, 0, -1, 0)),
    "L": (F(1, 1000), (3, 0, 0, 0)), "mL": (F(1, 10 ** 6), (3, 0, 0, 0)), "m^3": (F(1), (3, 0, 0, 0)),
    "J": (F(1), (2, 1, -2, 0)), "kJ": (F(1000), (2, 1, -2, 0)), "cal": (F("4.184"), (2, 1, -2, 0)), "kWh": (F(3600000), (2, 1, -2, 0)),
    "N": (F(1), (1, 1, -2, 0)), "kN": (F(1000), (1, 1, -2, 0)), "Pa": (F(1), (-1, 1, -2, 0)), "kPa": (F(1000), (-1, 1, -2, 0)),
    "W": (F(1), (2, 1, -3, 0)), "kW": (F(1000), (2, 1, -3, 0)), "A": (F(1), (0, 0, 0, 1)), "mA": (F(1, 1000), (0, 0, 0, 1)),
    "V": (F(1), (2, 1, -3, -1)), "ohm": (F(1), (2, 1, -3, -2)), "kg/m^3": (F(1), (-3, 1, 0, 0)), "g/cm^3": (F(1000), (-3, 1, 0, 0)),
    "kg*m/s": (F(1), (1, 1, -1, 0)), "m^2": (F(1), (2, 0, 0, 0)), "m/s^2": (F(1), (1, 0, -2, 0)),
}


def conversion(rng: random.Random, lvl: int) -> Dict[str, Any]:
    groups: Dict[Tuple[int, ...], List[str]] = {}
    for u, (_, d) in UNITS.items():
        groups.setdefault(d, []).append(u)
    dims = [d for d, us in groups.items() if len(us) >= 2]
    for _ in range(100):
        us = groups[pick(rng, dims)]
        u1, u2 = rng.sample(us, 2)
        v = F(rng.randint(1, 500 * lvl), pick(rng, [1, 1, 2, 4, 10]))
        res = v * UNITS[u1][0] / UNITS[u2][0]
        if is_terminating(res, 6) and res < 10 ** 9:
            break
    ratio = UNITS[u1][0] / UNITS[u2][0]
    q = f"Convert {fmt_num(v)} {u1} to {u2}."
    steps = [f"1 {u1} = {fmt_num(UNITS[u1][0])} SI units and 1 {u2} = {fmt_num(UNITS[u2][0])} SI units (same dimension).",
             f"{fmt_num(v)} × {fmt_num(UNITS[u1][0])} / {fmt_num(UNITS[u2][0])} = {fmt_num(res)}."]
    if "/" in fmt_num(ratio):
        steps = steps[:1] + [f"Result: {fmt_num(res)} {u2}."]
    return {"task": "unit_conversion", "template": f"sci.convert.{u1}->{u2}", "prompt": q,
            "response": "\n".join(steps) + "\n" + boxed("Final answer", fmt_num(res)) + f" {u2}",
            "spec": {"gold": fmt_num(res), "convert": {"value": fmt_num(v), "from": u1, "to": u2}, "step_check": True},
            "difficulty": lvl}


# formula id -> (output symbol, output SI unit, input symbols, description, fn)
FORMULAS = {
    "kinetic_energy": ("E", "J", ["m", "v"], "kinetic energy", lambda m, v: F(1, 2) * m * v * v),
    "momentum": ("p", "kg*m/s", ["m", "v"], "momentum", lambda m, v: m * v),
    "force": ("F", "N", ["m", "a"], "net force", lambda m, a: m * a),
    "ohm_voltage": ("V", "V", ["I", "R"], "voltage", lambda i, r: i * r),
    "power_elec": ("P", "W", ["V", "I"], "electrical power", lambda v, i: v * i),
    "density": ("rho", "kg/m^3", ["m", "Vol"], "density", lambda m, vol: m / vol),
    "work": ("W", "J", ["F", "d"], "work done", lambda f, d: f * d),
    "pressure": ("P", "Pa", ["F", "A"], "pressure", lambda f, a: f / a),
    "final_velocity": ("v", "m/s", ["u", "a", "t"], "final velocity", lambda u, a, t: u + a * t),
}
INPUT_UNITS = {"m": ["kg", "g"], "v": ["m/s", "km/h"], "a": ["m/s^2"], "I": ["A", "mA"], "R": ["ohm"], "V": ["V"],
               "Vol": ["m^3", "L"], "F": ["N", "kN"], "d": ["m", "km", "cm"], "A": ["m^2"], "u": ["m/s", "km/h"], "t": ["s", "min"]}
NAMES = {"m": "mass", "v": "speed", "a": "acceleration", "I": "current", "R": "resistance", "V": "voltage", "Vol": "volume",
         "F": "force", "d": "distance", "A": "area", "u": "initial speed", "t": "time"}


def physics(rng: random.Random, lvl: int) -> Dict[str, Any]:
    fid = pick(rng, sorted(FORMULAS))
    sym, out_u, ins, desc, fn = FORMULAS[fid]
    for _ in range(200):
        vals, si, parts = {}, {}, []
        for s in ins:
            u = pick(rng, INPUT_UNITS[s])
            x = F(rng.randint(1, 60 * lvl), pick(rng, [1, 2, 5]))
            if u == "km/h":
                x = F(rng.randint(1, 40)) * 18
            vals[s] = (fmt_num(x), u)
            si[s] = x * UNITS[u][0]
            parts.append(f"{NAMES[s]} {fmt_num(x)} {u}")
        res = fn(*[si[s] for s in ins])
        if is_terminating(res, 4) and res > 0:
            break
    q = f"An object or circuit has {', '.join(parts)}. Compute the {desc} in {out_u}."
    steps = [f"Convert to SI: " + ", ".join(f"{s} = {fmt_num(si[s])}" for s in ins) + ".",
             f"Apply the {desc} formula ({fid.replace('_', ' ')}): {sym} = {fmt_num(res)} {out_u}.",
             f"Dimension check: the result has units of {out_u}."]
    return {"task": "physics", "template": f"sci.physics.{fid}", "prompt": q,
            "response": "\n".join(steps) + "\n" + boxed("Final answer", fmt_num(res)) + f" {out_u}",
            "spec": {"gold": fmt_num(res), "physics": {"formula": fid, "inputs": vals, "target_unit": out_u}}, "difficulty": lvl + 1}


MOLAR = {"H": "1.008", "C": "12.011", "N": "14.007", "O": "15.999", "Na": "22.99", "Mg": "24.305", "Al": "26.982",
         "S": "32.06", "Cl": "35.45", "K": "39.098", "Ca": "40.078", "Fe": "55.845"}
# balanced reactions: list of (coef, formula, composition) reactants ; products
REACTIONS = [
    ([(2, "H2", {"H": 2}), (1, "O2", {"O": 2})], [(2, "H2O", {"H": 2, "O": 1})]),
    ([(1, "CH4", {"C": 1, "H": 4}), (2, "O2", {"O": 2})], [(1, "CO2", {"C": 1, "O": 2}), (2, "H2O", {"H": 2, "O": 1})]),
    ([(1, "N2", {"N": 2}), (3, "H2", {"H": 2})], [(2, "NH3", {"N": 1, "H": 3})]),
    ([(2, "Na", {"Na": 1}), (1, "Cl2", {"Cl": 2})], [(2, "NaCl", {"Na": 1, "Cl": 1})]),
    ([(4, "Fe", {"Fe": 1}), (3, "O2", {"O": 2})], [(2, "Fe2O3", {"Fe": 2, "O": 3})]),
    ([(2, "Mg", {"Mg": 1}), (1, "O2", {"O": 2})], [(2, "MgO", {"Mg": 1, "O": 1})]),
    ([(1, "CaCO3", {"Ca": 1, "C": 1, "O": 3})], [(1, "CaO", {"Ca": 1, "O": 1}), (1, "CO2", {"C": 1, "O": 2})]),
    ([(4, "Al", {"Al": 1}), (3, "O2", {"O": 2})], [(2, "Al2O3", {"Al": 2, "O": 3})]),
    ([(1, "C3H8", {"C": 3, "H": 8}), (5, "O2", {"O": 2})], [(3, "CO2", {"C": 1, "O": 2}), (4, "H2O", {"H": 2, "O": 1})]),
    ([(2, "K", {"K": 1}), (2, "H2O", {"H": 2, "O": 1})], [(2, "KOH", {"K": 1, "O": 1, "H": 1}), (1, "H2", {"H": 2})]),
    ([(1, "S", {"S": 1}), (1, "O2", {"O": 2})], [(1, "SO2", {"S": 1, "O": 2})]),
    ([(2, "C2H6", {"C": 2, "H": 6}), (7, "O2", {"O": 2})], [(4, "CO2", {"C": 1, "O": 2}), (6, "H2O", {"H": 2, "O": 1})]),
]


def _mm(comp: Dict[str, int]) -> F:
    return sum((F(MOLAR[e]) * k for e, k in comp.items()), F(0))


def stoichiometry(rng: random.Random, lvl: int) -> Dict[str, Any]:
    reac, prod = pick(rng, REACTIONS)
    eq = " + ".join(f"{c if c > 1 else ''}{f}" for c, f, _ in reac) + " -> " + " + ".join(f"{c if c > 1 else ''}{f}" for c, f, _ in prod)
    elems = sorted({e for _, _, comp in reac + prod for e in comp})
    mm_txt = ", ".join(f"{e} = {MOLAR[e]}" for e in elems)
    ci, fi, comp_i = pick(rng, reac)
    co, fo, comp_o = pick(rng, prod)
    mol_in = F(rng.randint(1, 20 * lvl), pick(rng, [1, 2, 4]))
    mass_in = mol_in * _mm(comp_i)
    mol_out = mol_in * F(co, ci)
    mass_out = mol_out * _mm(comp_o)
    q = (f"For the reaction {eq} (unbalanced as written; balance it first), how many grams of {fo} form from {fmt_num(mass_in)} g of "
         f"{fi} with all other reactants in excess? Molar masses (g/mol): {mm_txt}.")
    bal = " + ".join(f"{c} {f}" for c, f, _ in reac) + " -> " + " + ".join(f"{c} {f}" for c, f, _ in prod)
    steps = [f"Balanced: {bal}.", f"M({fi}) = {fmt_num(_mm(comp_i))} g/mol, M({fo}) = {fmt_num(_mm(comp_o))} g/mol.",
             f"Moles of {fi}: {fmt_num(mass_in)} / {fmt_num(_mm(comp_i))} = {fmt_num(mol_in)}.",
             f"Moles of {fo}: {fmt_num(mol_in)} × {co} / {ci} = {fmt_num(mol_out)}.",
             f"Mass of {fo}: {fmt_num(mol_out)} × {fmt_num(_mm(comp_o))} = {fmt_num(mass_out)} g."]
    q = q.replace(" (unbalanced as written; balance it first)", "") if rng.random() < 0.5 else q
    unbal = " + ".join(f for _, f, _ in reac) + " -> " + " + ".join(f for _, f, _ in prod)
    q = q.replace(eq, unbal)
    return {"task": "stoichiometry", "template": f"sci.stoich.{fi}->{fo}", "prompt": q,
            "response": "\n".join(steps) + "\n" + boxed("Final answer", fmt_num(mass_out)) + " g",
            "spec": {"gold": fmt_num(mass_out), "stoich": {"reactants": [f for _, f, _ in reac], "products": [f for _, f, _ in prod],
                                                          "given": fi, "given_mass": fmt_num(mass_in), "target": fo, "molar": {e: MOLAR[e] for e in elems}},
                     "step_check": True}, "difficulty": lvl + 1}
