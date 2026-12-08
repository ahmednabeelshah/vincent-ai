"""Corpus families: thin adapters over the verified generators (no generator logic is duplicated here).

An adapter takes a generator draft (``generators.*`` or :mod:`.planning`) and returns the corpus view of it:
``prompt`` / ``reference`` (training response) / ``verifier`` (reply checker block, see :mod:`.verify`) /
``cost`` (raw difficulty measured from the solver: steps, search size or AST size) / ``cost_measure``.
Adversarial / edge variants are produced by ``variant`` hooks:

* math & science  -- ``distractor``: an irrelevant numeric sentence is inserted (answer unchanged);
* code            -- ``bugfix`` items (buggy version must fail) and a hard-coded-visible-answer cheat that must fail
                     the hidden cases (enforced at build time for every code item);
* logic           -- ``shuffled``: statements / clues presented in a different order (answer unchanged);
* planning        -- ``unreachable``: the goal cannot be reached; the only correct answer is ``"impossible"``.
"""
from __future__ import annotations

import ast
import json
import math
import random
import re
from typing import Any, Callable, Dict, List, Optional

from ..generators import GENERATORS, coding
from ..generators.base import NAMES
from . import planning
from .verify import sudoku_solutions, zebra_solutions

FORMAT_MATH = " Put the final answer in \\boxed{}."


def _steps(text: str) -> int:
    return sum(1 for line in text.splitlines() if "=" in line or "→" in line)


# ------------------------------------------------------------------ math / science
def _distract(rng: random.Random, prompt: str) -> str:
    who = NAMES[rng.randrange(len(NAMES))]
    extra = f"({who}, who is not part of this problem, has {rng.randint(2, 97)} marbles and {rng.randint(2, 30)} stamps.)"
    # insert before the final question sentence
    cut = max(prompt.rfind(". "), prompt.rfind(".\n"))
    return prompt + " " + extra if cut < 0 else prompt[:cut + 1] + " " + extra + prompt[cut + 1:]


def math_adapter(draft: Dict[str, Any], rng: random.Random, variant: str) -> Optional[Dict[str, Any]]:
    gold = str(draft["spec"]["gold"])
    prompt = draft["prompt"]
    if variant == "distractor":
        prompt = _distract(rng, prompt)
    kind = "expression" if re.search(r"[a-z]", gold) else "number"
    if "," in gold:
        return None                                    # multi-valued answers are not offered by the strict checker
    ref = draft["response"]
    if "\\boxed" not in ref:
        return None
    cost = _steps(ref)
    nt = draft["spec"].get("nt")
    if nt:                                             # number theory: brute-force search size of the naive solver
        cost = round(math.log2(2 + max(abs(int(a)) for a in nt["args"])), 3)
    return {"prompt": prompt + FORMAT_MATH, "reference": ref,
            "verifier": {"kind": "math_exact", "answer": gold, "answer_kind": kind},
            "cost": cost, "cost_measure": "log2(search size)" if nt else "solution steps"}


# ------------------------------------------------------------------ code
def _cases_from_tests(tests: List[str], entry: str) -> List[Dict[str, Any]]:
    out = []
    for t in tests:
        node = ast.parse(t).body[0]
        assert isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare)
        call = node.test.left
        assert isinstance(call, ast.Call) and getattr(call.func, "id", None) == entry
        out.append({"args": [ast.literal_eval(a) for a in call.args], "expected": ast.literal_eval(node.test.comparators[0])})
    return out


def _extra_cases(src: str, entry: str, fam: str, rng: random.Random, have: set, k: int) -> List[Dict[str, Any]]:
    """Hidden cases: fresh inputs from the family's own input sampler, expected values from the trusted reference."""
    if fam not in coding.FAMILIES:
        return []
    ns: Dict[str, Any] = {}
    exec(compile(src, "<reference>", "exec"), ns)      # trusted reference written by the generator module
    isamp = coding.FAMILIES[fam][2]
    out = []
    for _ in range(60):
        try:
            args = isamp(rng, {})
            key = repr(args)
            if key in have:
                continue
            have.add(key)
            out.append({"args": list(args), "expected": ns[entry](*args)})
        except Exception:  # noqa: BLE001 - inputs the sampler needs params for are skipped
            continue
        if len(out) >= k:
            break
    return out


def code_adapter(draft: Dict[str, Any], rng: random.Random, variant: str) -> Optional[Dict[str, Any]]:
    spec = draft["spec"]
    entry = spec["entry_point"]
    tests = [t for t in spec["tests"].splitlines() if t.strip()]
    src = re.findall(r"```(?:python)?\s*\n(.*?)```", draft["response"], re.S)[0]
    fam = draft["template"].split(".")[2]
    cases = _cases_from_tests(tests, entry)
    have = {repr(tuple(c["args"])) for c in cases}
    if draft["task"] == "synthesis":
        visible, hidden = cases[:1], cases[1:]
    else:                                              # bug-fix: all listed tests are visible
        visible, hidden = cases, []
    hidden += _extra_cases(src, entry, fam, rng, have, 4)
    for c in visible:
        c["category"] = "visible"
    for c in hidden:
        c["category"] = "hidden"
    all_cases = visible + hidden
    try:
        json.dumps(all_cases)
    except TypeError:
        return None
    hidden_tests = [f"assert {entry}({', '.join(repr(a) for a in c['args'])}) == {c['expected']!r}" for c in hidden]
    cost = sum(1 for _ in ast.walk(ast.parse(src)))
    return {"prompt": draft["prompt"] + " Reply with exactly one ```python``` block.", "reference": draft["response"],
            "verifier": {"kind": "code_cases", "entry_point": entry, "cases": all_cases, "n_hidden": len(hidden)},
            "sandbox": {"tests": "\n".join(tests + hidden_tests), "buggy": spec.get("buggy")},
            "cost": cost, "cost_measure": "reference AST nodes"}


# ------------------------------------------------------------------ logic
JSON_FMT = " End your reply with one line 'Final answer: ' followed by the answer as JSON"


def kk_adapter(draft, rng, variant):
    prompt = draft["prompt"]
    if variant == "shuffled":
        head, *lines = prompt.split("\n")
        says, tail = lines[:-1], lines[-1]
        rng.shuffle(says)
        prompt = "\n".join([head] + says + [tail])
    gold = draft["spec"]["gold"]
    n = len(gold)
    reasoning = draft["response"].rsplit("\nFinal answer:", 1)[0]
    return {"prompt": prompt + JSON_FMT + ', e.g. {"Name": "knight", ...}.',
            "reference": reasoning + "\nFinal answer: " + json.dumps(gold),
            "verifier": {"kind": "json_answer", "answer": gold},
            "cost": (2 ** n) * n, "cost_measure": "brute-force assignments x statements"}


def zebra_adapter(draft, rng, variant):
    s = draft["spec"]
    sols = zebra_solutions(s["attrs"], s["vals"], s["clues"])
    if len(sols) != 1:
        return None
    lines = draft["prompt"].split("\n")
    head, clues = lines[0], lines[1:-1]
    if variant == "shuffled":
        texts = [c.split(". ", 1)[1] for c in clues]
        rng.shuffle(texts)
        clues = [f"{i + 1}. {t}" for i, t in enumerate(texts)]
    q = (" Give the complete arrangement: for every attribute, the list of its values for houses 1, 2, 3.")
    gold = sols[0]
    prompt = "\n".join([head] + clues) + "\n" + q.strip() + JSON_FMT + ", e.g. {\"" + s["attrs"][0] + "\": [\"...\", \"...\", \"...\"], ...}."
    reasoning = draft["response"].rsplit("\nFinal answer:", 1)[0]
    space = math.factorial(3) ** len(s["attrs"])
    return {"prompt": prompt, "reference": reasoning + "\nFinal answer: " + json.dumps(gold),
            "verifier": {"kind": "json_answer", "answer": gold},
            "cost": space * len(s["clues"]), "cost_measure": "arrangements x clues"}


def sudoku_adapter(draft, rng, variant):
    s = draft["spec"]
    sols, nodes = sudoku_solutions(s["givens"])
    if len(sols) != 1 or sols[0] != s["gold"]:
        return None
    rows = [s["gold"][i:i + 4] for i in range(0, 16, 4)]
    prompt = draft["prompt"].replace("Answer with the completed grid, one row per line.",
                                     "Give the completed grid." + JSON_FMT + ': a list of 4 row strings, e.g. ["1234", ...].')
    return {"prompt": prompt, "reference": "Filling forced cells row by row gives the unique solution.\nFinal answer: " + json.dumps(rows),
            "verifier": {"kind": "json_answer", "answer": rows},
            "cost": nodes, "cost_measure": "backtracking nodes"}


# ------------------------------------------------------------------ planning / instruction
def plan_adapter(draft, rng, variant):
    s = draft["spec"]
    ver = ({"kind": "plan", "domain": "jugs", "cap": s["cap"], "target": s["target"], "answer": s["answer"]}
           if s["kind"] == "jugs" else {"kind": "plan", "domain": "grid", "rows": s["rows"], "answer": s["answer"]})
    return {"prompt": draft["prompt"] + " End with one line 'Final answer: <JSON>'.", "reference": draft["response"],
            "verifier": ver, "cost": s["search_states"], "cost_measure": "BFS states"}


def instr_adapter(draft, rng, variant):
    cons = draft["spec"]["constraints"]
    return {"prompt": draft["prompt"], "reference": draft["response"],
            "verifier": {"kind": "constraints", "constraints": cons},
            "cost": len(cons), "cost_measure": "constraints"}


# ------------------------------------------------------------------ registry
def _gen(name: str) -> Callable:
    return GENERATORS[name].fn


FAMILIES: Dict[str, Dict[str, Any]] = {
    "math.word": {"gen": "math.word_problem", "adapt": math_adapter, "variant": "distractor"},
    "math.algebra": {"gen": "math.algebra", "adapt": math_adapter, "variant": "distractor"},
    "math.number_theory": {"gen": "math.number_theory", "adapt": math_adapter, "variant": "distractor"},
    "science.units": {"gen": "science.unit_conversion", "adapt": math_adapter, "variant": None},
    "science.physics": {"gen": "science.physics", "adapt": math_adapter, "variant": "distractor"},
    "science.stoichiometry": {"gen": "science.stoichiometry", "adapt": math_adapter, "variant": "distractor"},
    "code.synthesis": {"gen": "code.synthesis", "adapt": code_adapter, "variant": None},
    "code.bugfix": {"gen": "code.bugfix", "adapt": code_adapter, "variant": None, "always_adversarial": True},
    "logic.knights_knaves": {"gen": "logic.knights_knaves", "adapt": kk_adapter, "variant": "shuffled"},
    "logic.zebra": {"gen": "logic.zebra", "adapt": zebra_adapter, "variant": "shuffled"},
    "logic.sudoku4": {"gen": "logic.sudoku4", "adapt": sudoku_adapter, "variant": None, "small_answer_space": True},
    "planning.water_jugs": {"fn": planning.water_jugs, "adapt": plan_adapter, "variant": "unreachable", "variant_every": 10},
    "planning.grid_path": {"fn": planning.grid_path, "adapt": plan_adapter, "variant": "unreachable", "variant_every": 10},
    "instruction.multi_constraint": {"gen": "instruction.multi_constraint", "adapt": instr_adapter, "variant": None},
}

DOMAIN_OF = {f: f.split(".")[0] for f in FAMILIES}


def generate(family: str, seed: str, level: int, variant: str):
    """Draft + corpus view for one (family, seed, level, variant); None if the adapter rejects the draft."""
    spec = FAMILIES[family]
    rng = random.Random(seed)
    if "fn" in spec:
        draft = spec["fn"](rng, level, edge=(variant == "unreachable"))
    else:
        draft = _gen(spec["gen"])(rng, level)
    view = spec["adapt"](draft, random.Random(seed + ":variant"), variant)
    return draft, view
