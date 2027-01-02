"""Independent checkers for every generator family (N-version style).

This module deliberately imports NO generator module (a test enforces it): unit tables, formulas, solvers and
simulators are re-implemented here, and several checkers re-parse the rendered *prompt text* instead of trusting the
structured spec, so rendering bugs are caught too. Each checker returns an :class:`Outcome`; :func:`verify_batch`
dispatches a list of records and batches all code checks into one sandboxed interpreter per 400 cases
(``vincent.verifiers.run_python``: isolated ``-I`` interpreter, rlimits, timeout; each case additionally gets a 1 s
``setitimer`` alarm inside the sandbox so a looping mutant cannot stall the batch).

Arithmetic step check: every ``a op b ... = c`` chain in a response (numbers incl. fractions/decimals, ops + - × * / ÷)
is re-evaluated with exact ``Fraction`` arithmetic through a whitelisted AST evaluator -- a wrong intermediate step
rejects the record even if the final answer is right.
"""
from __future__ import annotations

import ast
import itertools
import json
import re
from dataclasses import dataclass
from fractions import Fraction as F
from typing import Any, Callable, Dict, List, Optional, Sequence

import jsonschema

from ...verifiers import check_constraint, extract_boxed, math_equal, run_python, verify_math
from .langid import detect

VERSION = "1.0.0"


@dataclass
class Outcome:
    ok: bool
    detail: str
    check: str
    version: str = VERSION


# ------------------------------------------------------------------ exact arithmetic
def safe_eval(expr: str) -> F:
    """Exact evaluation of + - * / % // ** (small int powers), unary -, max/min, numbers. Anything else raises."""
    def ev(n: ast.AST) -> F:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool):
            return F(str(n.value))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            v = ev(n.operand)
            return -v if isinstance(n.op, ast.USub) else v
        if isinstance(n, ast.BinOp):
            a, b = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Add):
                return a + b
            if isinstance(n.op, ast.Sub):
                return a - b
            if isinstance(n.op, ast.Mult):
                return a * b
            if isinstance(n.op, ast.Div):
                return a / b
            if isinstance(n.op, ast.Mod):
                return a % b
            if isinstance(n.op, ast.FloorDiv):
                return F(a // b)
            if isinstance(n.op, ast.Pow) and b.denominator == 1 and abs(b) <= 64:
                return a ** int(b)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("max", "min") and not n.keywords:
            vals = [ev(a) for a in n.args]
            return max(vals) if n.func.id == "max" else min(vals)
        raise ValueError(f"disallowed node {type(n).__name__}")
    return ev(ast.parse(expr, mode="eval"))


_NUMT = r"\(?-?\d+(?:\.\d+)?(?:/\d+)?\)?"
_STEP = re.compile(rf"(?<![\w.^/'])({_NUMT}(?:\s*[-+*/×÷]\s*{_NUMT})+)\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)(?![\w^(])")


def check_steps(text: str) -> Optional[str]:
    """Return None if all arithmetic steps are exact, else the first wrong step."""
    for m in _STEP.finditer(text):
        lhs = m.group(1).replace("×", "*").replace("÷", "/")
        try:
            if safe_eval(lhs) != F(m.group(2)):
                return m.group(0)
        except (ValueError, ZeroDivisionError, SyntaxError):
            return m.group(0)
    return None


def _math_core(rec: Dict[str, Any], name: str) -> Optional[Outcome]:
    s = rec["spec"]
    r = verify_math(rec["response"], s["gold"])
    if not r.ok:
        return Outcome(False, f"final answer: {r.detail}", name)
    if s.get("step_check"):
        bad = check_steps(rec["response"])
        if bad:
            return Outcome(False, f"wrong step: {bad}", name)
    return None


def c_word(rec):
    o = _math_core(rec, "math.word")
    if o:
        return o
    v = safe_eval(rec["spec"]["expr"])
    nums_prompt = set(re.findall(r"\d+(?:\.\d+)?", rec["prompt"]))
    nums_expr = set(re.findall(r"\d+(?:\.\d+)?", rec["spec"]["expr"])) - {"100", "2", "1", "0"}
    if not nums_expr <= nums_prompt:
        return Outcome(False, f"expr uses numbers absent from prompt: {sorted(nums_expr - nums_prompt)}", "math.word")
    return Outcome(math_equal(str(v.numerator) + ("/" + str(v.denominator) if v.denominator > 1 else ""), rec["spec"]["gold"]).ok,
                   f"expr={v}", "math.word")


def c_algebra(rec):
    import sympy as sp
    o = _math_core(rec, "math.algebra_sympy")
    if o:
        return o
    sy = rec["spec"]["sympy"]
    x, y = sp.symbols("x y")
    eqs = [sp.sympify(e) for e in sy["eqs"]]
    t = sy["target"]
    if sy["kind"] in ("linear", "system"):
        sols = sp.solve(eqs, [x, y] if sy["kind"] == "system" else [x], dict=True)
        if len(sols) != 1:
            return Outcome(False, f"{len(sols)} solutions", "math.algebra_sympy")
        val = sp.sympify(t.replace("x", "(X)").replace("y", "(Y)").replace("X", str(sols[0][x])).replace("Y", str(sols[0].get(y, 0))))
    elif t in ("max_root", "sum_sq_roots"):
        roots = sp.roots(sp.Poly(eqs[0], x))
        rs = [r for r, m in roots.items() for _ in range(m)]
        val = max(rs) if t == "max_root" else sum(r * r for r in rs)
    elif t == "expand":
        diff = sp.expand(eqs[0] - sp.sympify(rec["spec"]["gold"].replace("^", "**").replace("x", "*x").lstrip("*").replace(" *x", " x")
                                             if False else 0))
        gold = sp.parse_expr(rec["spec"]["gold"].replace("^", "**"), transformations=sp.parsing.sympy_parser.standard_transformations
                             + (sp.parsing.sympy_parser.implicit_multiplication_application,))
        return Outcome(sp.expand(eqs[0] - gold) == 0 and diff is not None, "sympy expand", "math.algebra_sympy")
    elif t.startswith("deriv_at:"):
        val = sp.diff(eqs[0], x).subs(x, int(t.split(":")[1]))
    else:  # min_int_gt: smallest integer with expr > 0
        bound = sp.solve(sp.Eq(eqs[0], 0), x)[0]
        val = sp.floor(bound) + 1
    return Outcome(sp.simplify(val - sp.Rational(rec["spec"]["gold"])) == 0, f"sympy={val}", "math.algebra_sympy")


def c_nt(rec):
    from sympy import divisor_count, divisor_sigma, ilcm, mod_inverse, totient
    from sympy.ntheory.modular import crt
    o = _math_core(rec, "math.nt_sympy")
    if o:
        return o
    k, a = rec["spec"]["nt"]["kind"], rec["spec"]["nt"]["args"]
    val = {"modinv": lambda: mod_inverse(a[0], a[1]), "crt": lambda: crt([a[1], a[3]], [a[0], a[2]])[0],
           "totient": lambda: totient(a[0]), "ndiv": lambda: divisor_count(a[0]), "lastdigits": lambda: pow(a[0], a[1], 100),
           "lcm3": lambda: ilcm(*a), "sigma": lambda: divisor_sigma(a[0])}[k]()
    return Outcome(int(val) == int(rec["spec"]["gold"]), f"sympy={val}", "math.nt_sympy")


# ------------------------------------------------------------------ science (independent unit table)
_L, _M, _T, _I = (1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)


def _d(*parts):
    out = [0, 0, 0, 0]
    for base, p in parts:
        for i in range(4):
            out[i] += base[i] * p
    return tuple(out)


U2: Dict[str, tuple] = {
    "m": ("1", _L), "km": ("1e3", _L), "cm": ("1e-2", _L), "mm": ("1e-3", _L), "mi": ("1609.344", _L), "ft": ("0.3048", _L),
    "in": ("0.0254", _L), "kg": ("1", _M), "g": ("1e-3", _M), "lb": ("0.45359237", _M), "t": ("1e3", _M), "s": ("1", _T),
    "min": ("60", _T), "h": ("3600", _T), "ms": ("1e-3", _T), "m/s": ("1", _d((_L, 1), (_T, -1))),
    "km/h": ("5/18", _d((_L, 1), (_T, -1))), "L": ("1e-3", _d((_L, 3))), "mL": ("1e-6", _d((_L, 3))), "m^3": ("1", _d((_L, 3))),
    "m^2": ("1", _d((_L, 2))), "J": ("1", _d((_M, 1), (_L, 2), (_T, -2))), "kJ": ("1e3", _d((_M, 1), (_L, 2), (_T, -2))),
    "cal": ("4.184", _d((_M, 1), (_L, 2), (_T, -2))), "kWh": ("3.6e6", _d((_M, 1), (_L, 2), (_T, -2))),
    "N": ("1", _d((_M, 1), (_L, 1), (_T, -2))), "kN": ("1e3", _d((_M, 1), (_L, 1), (_T, -2))),
    "Pa": ("1", _d((_M, 1), (_L, -1), (_T, -2))), "kPa": ("1e3", _d((_M, 1), (_L, -1), (_T, -2))),
    "W": ("1", _d((_M, 1), (_L, 2), (_T, -3))), "kW": ("1e3", _d((_M, 1), (_L, 2), (_T, -3))), "A": ("1", _I), "mA": ("1e-3", _I),
    "V": ("1", _d((_M, 1), (_L, 2), (_T, -3), (_I, -1))), "ohm": ("1", _d((_M, 1), (_L, 2), (_T, -3), (_I, -2))),
    "kg/m^3": ("1", _d((_M, 1), (_L, -3))), "g/cm^3": ("1e3", _d((_M, 1), (_L, -3))), "kg*m/s": ("1", _d((_M, 1), (_L, 1), (_T, -1))),
    "m/s^2": ("1", _d((_L, 1), (_T, -2))),
}


def _u(name: str):
    f, dim = U2[name]
    return F(f) if "e" not in f else F(float(f)).limit_denominator(10 ** 9), dim


def c_convert(rec):
    m = re.match(r"Convert (\S+) (\S+) to (\S+)\.$", rec["prompt"])
    if not m:
        return Outcome(False, "unparseable prompt", "sci.units")
    (f1, d1), (f2, d2) = _u(m.group(2)), _u(m.group(3))
    if d1 != d2:
        return Outcome(False, "dimension mismatch", "sci.units")
    val = F(m.group(1)) * f1 / f2
    b = extract_boxed(rec["response"])
    return Outcome(b is not None and F(b) == val and math_equal(b, rec["spec"]["gold"]).ok, f"value={val}", "sci.units")


# formula -> (dimension-producing function over input dims, value function over SI values)
FORM2: Dict[str, Callable[..., F]] = {
    "kinetic_energy": lambda m, v: m * v ** 2 / 2, "momentum": lambda m, v: m * v, "force": lambda m, a: m * a,
    "ohm_voltage": lambda i, r: i * r, "power_elec": lambda v, i: v * i, "density": lambda m, vol: m / vol,
    "work": lambda f, d: f * d, "pressure": lambda f, a: f / a, "final_velocity": lambda u, a, t: u + a * t,
}
DIMF = {"kinetic_energy": lambda m, v: _add(m, v, v), "momentum": lambda m, v: _add(m, v), "force": lambda m, a: _add(m, a),
        "ohm_voltage": lambda i, r: _add(i, r), "power_elec": lambda v, i: _add(v, i), "density": lambda m, vol: _add(m, _neg(vol)),
        "work": lambda f, d: _add(f, d), "pressure": lambda f, a: _add(f, _neg(a)), "final_velocity": lambda u, a, t: _same(u, _add(a, t))}


def _add(*ds):
    return tuple(sum(x) for x in zip(*ds))


def _neg(d):
    return tuple(-x for x in d)


def _same(a, b):
    return a if a == b else None


def c_physics(rec):
    p = rec["spec"]["physics"]
    ins = list(p["inputs"].values())
    si = [F(v) * _u(u)[0] for v, u in ins]
    dims = [_u(u)[1] for _, u in ins]
    dim_out = DIMF[p["formula"]](*dims)
    if dim_out is None or dim_out != _u(p["target_unit"])[1]:
        return Outcome(False, f"dimension check failed {dim_out}", "sci.physics_dim")
    val = FORM2[p["formula"]](*si) / _u(p["target_unit"])[0]
    b = extract_boxed(rec["response"])
    for v, u in ins:
        if f"{v} {u}" not in rec["prompt"]:
            return Outcome(False, f"input {v} {u} not in prompt", "sci.physics_dim")
    return Outcome(b is not None and F(b) == val, f"value={val}", "sci.physics_dim")


def _composition(formula: str) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", formula):
        out[el] = out.get(el, 0) + int(n or 1)
    return out


def balance(reactants: Sequence[str], products: Sequence[str]) -> List[int]:
    """Smallest positive integer coefficients via the nullspace of the element-balance matrix (sympy, exact)."""
    import sympy as sp
    species = list(reactants) + list(products)
    comps = [_composition(s) for s in species]
    elems = sorted({e for c in comps for e in c})
    M = sp.Matrix([[c.get(e, 0) * (1 if i < len(reactants) else -1) for i, c in enumerate(comps)] for e in elems])
    ns = M.nullspace()
    if len(ns) != 1:
        raise ValueError("reaction not uniquely balanceable")
    v = ns[0]
    lcm = sp.ilcm(*[x.q for x in v])
    v = [int(x * lcm) for x in v]
    g = sp.igcd(*v)
    v = [x // g for x in v]
    return [-x for x in v] if v[0] < 0 else v


def c_stoich(rec):
    s = rec["spec"]["stoich"]
    coef = balance(s["reactants"], s["products"])
    species = s["reactants"] + s["products"]
    molar = {e: F(m) for e, m in s["molar"].items()}
    mm = lambda f: sum((molar[e] * k for e, k in _composition(f).items()), F(0))  # noqa: E731
    for e, m in s["molar"].items():
        if f"{e} = {m}" not in rec["prompt"]:
            return Outcome(False, f"molar mass {e} not in prompt", "sci.stoich")
    ci, co = coef[species.index(s["given"])], coef[species.index(s["target"])]
    val = F(s["given_mass"]) / mm(s["given"]) * co / ci * mm(s["target"])
    o = _math_core(rec, "sci.stoich")
    if o:
        return o
    return Outcome(F(rec["spec"]["gold"]) == val, f"coef={coef} mass={val}", "sci.stoich")


# ------------------------------------------------------------------ code (batched sandbox)
_HARNESS = r'''
import json, signal
def _alarm(*a):
    raise TimeoutError()
signal.signal(signal.SIGALRM, _alarm)
def _run(code, tests):
    ns = {}
    try:
        signal.setitimer(signal.ITIMER_REAL, 1.0)
        exec(code, ns)
        for t in tests:
            exec(t, ns)
        return True
    except BaseException:
        return False
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
out = []
for c in CASES:
    good = _run(c["code"], c["tests"])
    bad_fails = (not _run(c["buggy"], c["tests"])) if c.get("buggy") else True
    out.append(("1" if good else "0") + ("1" if bad_fails else "0"))
print("RESULT:" + "".join(out))
'''


def _extract_code(text: str) -> str:
    m = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def code_batch(recs: Sequence[Dict[str, Any]], chunk: int = 400) -> List[Outcome]:
    outs: List[Outcome] = []
    for a in range(0, len(recs), chunk):
        part = recs[a:a + chunk]
        cases = []
        for r in part:
            tests = [t for t in r["spec"]["tests"].splitlines() if t.strip()]
            cases.append({"code": _extract_code(r["response"]), "tests": tests, "buggy": r["spec"].get("buggy")})
        res = run_python("import json\nCASES = json.loads(" + repr(json.dumps(cases)) + ")\n" + _HARNESS, timeout=max(10.0, 0.05 * len(cases) + 5))
        flags = re.findall(r"RESULT:([01]*)", res.meta.get("stdout", ""))
        flags = flags[0] if flags else ""
        for i, r in enumerate(part):
            ntests = len([t for t in r["spec"]["tests"].splitlines() if t.strip().startswith("assert")])
            if len(flags) < 2 * (i + 1):
                outs.append(Outcome(False, f"sandbox failed: {res.detail[-120:]}", "code.sandbox"))
            elif ntests < 3:
                outs.append(Outcome(False, "fewer than 3 tests", "code.sandbox"))
            elif flags[2 * i] != "1":
                outs.append(Outcome(False, "reference solution fails tests", "code.sandbox"))
            elif flags[2 * i + 1] != "1":
                outs.append(Outcome(False, "buggy version passes all tests (equivalent mutant)", "code.sandbox"))
            else:
                outs.append(Outcome(True, f"{ntests} tests pass in sandbox" + ("; buggy fails" if r["spec"].get("buggy") else ""), "code.sandbox"))
    return outs


# ------------------------------------------------------------------ logic
_KK_PAT = [
    (re.compile(r"^(\w+) is a (knight|knave)$"), lambda m: ("is", m[1], m[2] == "knight")),
    (re.compile(r"^(\w+) and (\w+) are the same kind$"), lambda m: ("same", m[1], m[2])),
    (re.compile(r"^exactly (\d+) of us (?:is a knight|are knights)$"), lambda m: ("count", int(m[1]))),
    (re.compile(r"^(\w+) is a knight or (\w+) is a knight$"), lambda m: ("or", m[1], m[2])),
    (re.compile(r"^if (\w+) is a knight then (\w+) is a knight$"), lambda m: ("imp", m[1], m[2])),
]


def c_kk(rec):
    stm = re.findall(r'^(\w+) says: "(.*)\."$', rec["prompt"], re.M)
    people = [p for p, _ in stm]
    parsed = []
    for p, s in stm:
        if s.startswith(("Exactly", "If")):
            s = s[0].lower() + s[1:]
        for pat, mk in _KK_PAT:
            m = pat.match(s)
            if m:
                parsed.append((p, mk(m)))
                break
        else:
            return Outcome(False, f"unparseable statement {s!r}", "logic.kk_bruteforce")
    def truth(st, a):
        k = st[0]
        return {"is": lambda: a[st[1]] == st[2], "same": lambda: a[st[1]] == a[st[2]], "count": lambda: sum(a.values()) == st[1],
                "or": lambda: a[st[1]] or a[st[2]], "imp": lambda: (not a[st[1]]) or a[st[2]]}[k]()
    sols = [a for a in (dict(zip(people, b)) for b in itertools.product([True, False], repeat=len(people)))
            if all(a[p] == truth(st, a) for p, st in parsed)]
    if len(sols) != 1:
        return Outcome(False, f"{len(sols)} solutions", "logic.kk_bruteforce")
    final = rec["response"].rsplit("Final answer:", 1)[-1]
    claimed = dict(re.findall(r"(\w+) is a (knight|knave)", final))
    ok = all(claimed.get(p) == ("knight" if sols[0][p] else "knave") for p in people)
    return Outcome(ok, "unique solution matches" if ok else "answer mismatch", "logic.kk_bruteforce")


def c_zebra(rec):
    s = rec["spec"]
    attrs, vals = s["attrs"], s["vals"]
    def holds(c, sol):
        pos = lambda a, v: sol[a].index(v)  # noqa: E731
        k = c[0]
        if k == "pos":
            return pos(c[1], c[2]) == c[3]
        if k == "notpos":
            return pos(c[1], c[2]) != c[3]
        d = pos(c[3], c[4]) - pos(c[1], c[2])
        return {"same": d == 0, "left": d == 1, "next": abs(d) == 1}[k]
    sols = []
    for combo in itertools.product(*[itertools.permutations(vals[a]) for a in attrs]):
        sol = dict(zip(attrs, combo))
        if all(holds(c, sol) for c in s["clues"]):
            sols.append(sol)
    if len(sols) != 1:
        return Outcome(False, f"{len(sols)} solutions", "logic.zebra_bruteforce")
    qa, qv = s["question"]
    ans = sols[0][qa].index(qv) + 1
    if len(re.findall(r"^\d+\. ", rec["prompt"], re.M)) != len(s["clues"]):
        return Outcome(False, "clue count mismatch with prompt", "logic.zebra_bruteforce")
    return Outcome(extract_boxed(rec["response"]) == str(ans), f"house {ans}", "logic.zebra_bruteforce")


def _sud_solutions(g: List[int], limit: int = 2) -> List[List[int]]:
    out: List[List[int]] = []
    def ok(g, i, v):
        r, c = divmod(i, 4)
        box = [(r // 2 * 2 + dr) * 4 + c // 2 * 2 + dc for dr in (0, 1) for dc in (0, 1)]
        return all(g[r * 4 + j] != v for j in range(4)) and all(g[j * 4 + c] != v for j in range(4)) and all(g[b] != v for b in box)
    def rec_(g):
        if len(out) >= limit:
            return
        if 0 not in g:
            out.append(list(g))
            return
        i = g.index(0)
        for v in range(1, 5):
            if ok(g, i, v):
                g[i] = v
                rec_(g)
                g[i] = 0
    rec_(list(g))
    return out


def c_sudoku(rec):
    rows = re.findall(r"^([1-4.](?: [1-4.]){3})$", rec["prompt"], re.M)
    if len(rows) != 4:
        return Outcome(False, "grid not found in prompt", "logic.sudoku_solver")
    g = [0 if t == "." else int(t) for r in rows for t in r.split()]
    sols = _sud_solutions(g)
    if len(sols) != 1:
        return Outcome(False, f"{len(sols)} solutions", "logic.sudoku_solver")
    ans = re.findall(r"^([1-4](?: [1-4]){3})$", rec["response"].rsplit("Final answer:", 1)[-1], re.M)
    got = [int(t) for r in ans for t in r.split()]
    return Outcome(got == sols[0], "unique solution matches" if got == sols[0] else "answer mismatch", "logic.sudoku_solver")


# ------------------------------------------------------------------ multilingual, long context, instructions
def c_multilingual(rec):
    o = _math_core(rec, "ml.langid_math")
    if o:
        return o
    lang = rec["spec"]["lang"]
    lp, lr = detect(rec["prompt"]), detect(rec["response"])
    ok = lp == lang and lr == lang
    return Outcome(ok, f"langid prompt={lp} response={lr} expected={lang}", "ml.langid_math")


def c_long(rec):
    doc = rec["prompt"].split("\n\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
    q = rec["prompt"].rsplit("Question: ", 1)[1]
    codes = dict(re.findall(r"^The access code for vault (\w+) is (\d+)\.$", doc, re.M))
    ships = re.findall(r"^Shipment \d+: (\d+) crates of (\w+) went from (\w+) to (\w+) on day \d+\.$", doc, re.M)
    if len(ships) + len(codes) != len(doc.splitlines()):
        return Outcome(False, "unparseable ledger lines", "lc.reparse")
    if m := re.match(r"What is the access code for vault (\w+)\?", q):
        gold = codes.get(m[1])
    elif m := re.match(r"List the access codes for vaults (.+) in that order", q):
        gold = ", ".join(codes.get(v, "?") for v in m[1].split(", "))
    elif m := re.match(r"How many crates in total were shipped to (\w+)\?", q):
        gold = str(sum(int(n) for n, _, _, to in ships if to == m[1]))
    elif m := re.match(r"How many shipments carried (\w+)\?", q):
        gold = str(sum(1 for _, g, _, _ in ships if g == m[1]))
    else:
        return Outcome(False, "unknown question", "lc.reparse")
    ans = extract_boxed(rec["response"]) or rec["response"].rsplit("Final answer:", 1)[-1].strip()
    return Outcome(gold is not None and ans == gold, f"reparsed={gold}", "lc.reparse")


def c_instr(rec):
    text = rec["response"]
    fails = []
    for c in rec["spec"]["constraints"]:
        if c["type"] == "keyword_count":
            n = len(re.findall(rf"(?<![\w]){re.escape(c['word'])}(?![\w])", text, re.I))
            ok = n == c["n"]
        elif c["type"] == "title":
            ok = bool(re.match(r"^<<[^<>\n]+>>", text.strip()))
        else:
            ok = check_constraint(text, c)
        if not ok:
            fails.append(c["type"])
    return Outcome(not fails and bool(rec["spec"]["constraints"]), "failed: " + ",".join(fails) if fails else "all constraints hold", "if.constraints")


# ------------------------------------------------------------------ agentic / tools / structured
def c_agent(rec):
    files = dict(rec["spec"]["initial"])
    lines = rec["response"].splitlines()
    acts = [(i, json.loads(l[len("Action: "):])) for i, l in enumerate(lines) if l.startswith("Action: ")]
    if not acts:
        return Outcome(False, "no actions", "agent.replay")
    last_calc = None
    for i, a in acts:
        t, g = a["tool"], a["args"]
        try:
            if t == "list_dir":
                pre = g["path"].rstrip("/") + "/"
                obs = json.dumps(sorted({p[len(pre):].split("/")[0] for p in files if p.startswith(pre)}))
            elif t == "read_file":
                obs = files[g["path"]]
            elif t == "write_file":
                files[g["path"]] = g["content"]
                obs = "ok"
            elif t == "move":
                files[g["dst"]] = files.pop(g["src"])
                obs = "ok"
            elif t == "delete":
                del files[g["path"]]
                obs = "ok"
            elif t == "calculator":
                if not re.fullmatch(r"[\d\s+\-*/().]+", g["expression"]):
                    return Outcome(False, "bad calculator expression", "agent.replay")
                v = safe_eval(g["expression"])
                obs = str(v.numerator) if v.denominator == 1 else str(float(v)) if F(str(float(v))) == v else f"{v.numerator}/{v.denominator}"
                last_calc = v
            else:
                return Outcome(False, f"unknown tool {t}", "agent.replay")
        except (KeyError, ZeroDivisionError) as e:
            return Outcome(False, f"tool error {e!r}", "agent.replay")
        rec_obs = lines[i + 1][len("Observation: "):] if i + 1 < len(lines) and lines[i + 1].startswith("Observation: ") else None
        if rec_obs != obs.replace("\n", "\\n"):
            return Outcome(False, f"observation mismatch at {t}", "agent.replay")
    goal = rec["spec"]["goal"]
    if "answer" in goal:
        fin = rec["response"].rsplit("Final answer:", 1)[-1]
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", fin)
        ok = last_calc is not None and bool(nums) and F(nums[-1]) == last_calc and math_equal(nums[-1], goal["answer"]).ok
        return Outcome(ok, "final answer matches replay" if ok else "answer mismatch", "agent.replay")
    for p, c in goal["files"].items():
        if files.get(p) != c:
            return Outcome(False, f"goal file {p} wrong", "agent.replay")
    for p in goal["absent"]:
        if p in files:
            return Outcome(False, f"{p} should be absent", "agent.replay")
    return Outcome(True, f"{len(acts)} actions replayed, goal state reached", "agent.replay")


def c_tool(rec):
    m = re.search(r"^TOOLS: (.*)$", rec["prompt"], re.M)
    try:
        tools = {t["name"]: t for t in json.loads(m[1])} if m else {}
        call = json.loads(rec["response"])
    except ValueError:
        return Outcome(False, "invalid json", "tool.schema")
    if call.get("name") not in tools:
        return Outcome(False, "function not offered", "tool.schema")
    try:
        jsonschema.validate(call.get("arguments"), tools[call["name"]]["parameters"])
    except jsonschema.ValidationError as e:
        return Outcome(False, f"schema: {e.message[:80]}", "tool.schema")
    ok = call["name"] == rec["spec"]["gold_name"] and call["arguments"] == rec["spec"]["gold_args"]
    user = rec["prompt"].split("USER: ", 1)[1]
    for v in call["arguments"].values():
        if isinstance(v, str) and v not in user and v not in ("celsius", "fahrenheit", "none", "daily", "weekly", "USD", "EUR", "JPY", "GBP", "INR"):
            return Outcome(False, f"argument {v!r} not grounded in request", "tool.schema")
    return Outcome(ok, "valid call" if ok else "slot mismatch", "tool.schema")


def c_struct(rec):
    m = re.search(r"^SCHEMA: (.*)$", rec["prompt"], re.M)
    try:
        schema = json.loads(m[1])
        obj = json.loads(rec["response"])
        jsonschema.validate(obj, schema)
    except (ValueError, TypeError, jsonschema.ValidationError) as e:
        return Outcome(False, f"invalid: {str(e)[:80]}", "struct.jsonschema")
    if "total_price" in obj and abs(obj["total_price"] - obj["unit_price"] * obj["quantity"]) > 1e-9:
        return Outcome(False, "derived field wrong", "struct.jsonschema")
    text = rec["prompt"].split("TEXT: ", 1)[1]
    for k, v in obj.items():
        for s in (v if isinstance(v, list) else [v]):
            if isinstance(s, str) and s not in text:
                return Outcome(False, f"value {s!r} not in text", "struct.jsonschema")
    return Outcome(obj == rec["spec"]["gold"], "valid and matches", "struct.jsonschema")


CHECKS: Dict[str, Callable[[Dict[str, Any]], Outcome]] = {
    "math.word": c_word, "math.algebra_sympy": c_algebra, "math.nt_sympy": c_nt, "sci.units": c_convert,
    "sci.physics_dim": c_physics, "sci.stoich": c_stoich, "logic.kk_bruteforce": c_kk, "logic.zebra_bruteforce": c_zebra,
    "logic.sudoku_solver": c_sudoku, "ml.langid_math": c_multilingual, "lc.reparse": c_long, "if.constraints": c_instr,
    "agent.replay": c_agent, "tool.schema": c_tool, "struct.jsonschema": c_struct,
}
BATCH_CHECKS = {"code.sandbox"}


def verify_one(rec: Dict[str, Any]) -> Outcome:
    if rec["verifier"] in BATCH_CHECKS:
        return code_batch([rec])[0]
    try:
        return CHECKS[rec["verifier"]](rec)
    except Exception as e:  # noqa: BLE001 -- a crashing checker is a rejection, never an acceptance
        return Outcome(False, f"checker error {type(e).__name__}: {e}"[:200], rec["verifier"])


def verify_batch(recs: Sequence[Dict[str, Any]]) -> List[Outcome]:
    out: List[Optional[Outcome]] = [None] * len(recs)
    code_idx = [i for i, r in enumerate(recs) if r["verifier"] in BATCH_CHECKS]
    for i, o in zip(code_idx, code_batch([recs[i] for i in code_idx]) if code_idx else []):
        out[i] = o
    for i, r in enumerate(recs):
        if out[i] is None:
            out[i] = verify_one(r)
    return out  # type: ignore[return-value]
