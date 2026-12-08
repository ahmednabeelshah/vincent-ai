"""Independent adversarial verification of coding candidates (differential testing).

A candidate can pass the cases it was shown (the visible example) or even every fixed hidden
case (by hard-coding a lookup table) without being correct. This verifier generates NEW inputs
independently of the candidate and checks the candidate against an operator oracle on them:

* inputs: type- and shape-preserving mutations of the operator contract's case inputs (seeded by
  task id and seed only, never by the candidate): ints near the originals and near squares /
  powers of two, strings with characters replaced by others of the same Unicode category,
  whitespace variants, lists resized and refilled, operation sequences re-timed and re-ordered.
  Inputs identical to a contract case are dropped, so the generated cases are disjoint from
  anything a candidate could have hard-coded from the contract;
* oracle: the operator's REFERENCE implementation, run in the same sandbox
  (``code_checks.run_value``); inputs on which the reference raises or returns non-JSON are
  outside the specified domain and dropped. There is no brute-force oracle in these suites, and
  no metamorphic relation beyond the reference: where a task has neither, it is ``unsupported``;
* check: the candidate runs through ``code_checks.check_source`` with the generated cases as a
  host-side contract (same sandbox, seccomp, host-side comparison as the normal contracts).

Workspace tasks: ``WorkspaceOracle`` / ``verify_workspace`` mutate seed inputs of an operator driver
(``drive(*args)`` exercising the package), label them by running the operator's REFERENCE package
tree in the sandbox (inputs where it raises are dropped), and run them against the candidate tree
with host-side comparison (``package_checks``). Adversarial-suite workspace tasks without such an
oracle remain ``unsupported``.
Limitation: differential testing only finds disagreements with the reference on the generated
distribution; a wrong candidate that agrees on all generated inputs passes.
"""
from __future__ import annotations

import hashlib
import json
import random
import unicodedata
from dataclasses import dataclass
from pathlib import PurePosixPath

from ..code_checks import _case_input, _canonical, check_source, run_value
from ..verifiers import extract_code

DEFAULT_CASES = 24
_WHITESPACE = [" ", "\t", "\n", "　", " ", " "]
_DIGITS = {"ascii": "0123456789", "arabic": "٠١٢٣٤٥٦٧٨٩",
           "fullwidth": "０１２３４５６７８９"}


@dataclass
class IndependentVerdict:
    status: str                  # passed | failed | skipped | unsupported
    detail: str
    generated: int = 0           # usable generated cases (reference succeeded)
    failing_index: int | None = None


# ------------------------------------------------------------------ input generation

def _same_category(ch: str, rng: random.Random) -> str:
    cat = unicodedata.category(ch)
    if cat == "Nd":
        block = next((b for b in _DIGITS.values() if ch in b), _DIGITS["ascii"])
        return rng.choice(block)
    if cat.startswith("Z") or ch in "\t\n\r":
        return rng.choice(_WHITESPACE)
    if cat in ("Lu", "Ll"):
        if ch.isascii():
            return rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ" if cat == "Lu" else "abcdefghijklmnopqrstuvwxyz")
        for _ in range(8):
            other = chr(max(0, ord(ch) + rng.randint(-12, 12)))
            if unicodedata.category(other) == cat:
                return other
    return ch


def _mutate_str(value: str, rng: random.Random, alphabet: str = "") -> str:
    chars = list(value)
    op = rng.random()
    if chars and op < 0.45:
        for _ in range(rng.randint(1, min(3, len(chars)))):
            i = rng.randrange(len(chars))
            chars[i] = _same_category(chars[i], rng)
    elif chars and op < 0.6:
        # re-order (e.g. brackets): same multiset of characters, different structure
        i = rng.randrange(len(chars))
        j = rng.randrange(i, len(chars)) + 1
        middle = chars[i:j]
        rng.shuffle(middle)
        chars[i:j] = middle
    elif alphabet and op < 0.7:
        for _ in range(rng.randint(1, 3)):
            chars.insert(rng.randint(0, len(chars)), rng.choice(alphabet))
    elif chars and op < 0.75:
        i = rng.randrange(len(chars))
        chars.insert(i, chars[i])
    elif chars and op < 0.85:
        chars.pop(rng.randrange(len(chars)))
    else:
        side = rng.choice(_WHITESPACE[:2] + [""])
        return side + value + rng.choice([" ", "", "\t"])
    return "".join(chars)


def _mutate_int(value: int, rng: random.Random) -> int:
    choice = rng.random()
    if choice < 0.35:
        return value + rng.choice([-2, -1, 1, 2, 3])
    if choice < 0.55:
        k = rng.randint(1, max(2, abs(value).bit_length() // 2 + 1))
        return k * k + rng.choice([-1, 0, 1])
    if choice < 0.7:
        k = rng.randint(1, max(2, abs(value).bit_length() + 1))
        return 2 ** k + rng.choice([-1, 0, 1])
    if choice < 0.85:
        return value * rng.randint(2, 7) + rng.randint(0, 3)
    return rng.randint(-3, 20)


def _shape(value):
    if isinstance(value, bool) or value is None:
        return type(value).__name__
    if isinstance(value, (int, float)):
        return "num"
    if isinstance(value, list):
        return ("list", tuple(sorted({repr(_shape(v)) for v in value})))
    if isinstance(value, dict):
        return ("dict", tuple(sorted(value)))
    return type(value).__name__


def _mutate(value, rng: random.Random, pool: list, alphabet: str = ""):
    if isinstance(value, bool) or value is None:
        return value if rng.random() < 0.5 or value is None else not value
    if isinstance(value, int):
        return _mutate_int(value, rng)
    if isinstance(value, float):
        return round(value * rng.uniform(0.25, 3.0) + rng.choice([0.0, 0.5, -0.5]), 2)
    if isinstance(value, str):
        return _mutate_str(value, rng, alphabet)
    if isinstance(value, list):
        shapes = {repr(_shape(v)) for v in value}
        if len(value) > 1 and len(shapes) > 1:
            # heterogeneous: a record such as ("0.29", 3); keep its arity, mutate positionally
            return [_mutate(v, rng, pool, alphabet) for v in value]
        items = list(value) or pool[:8]
        if not items:
            return []
        size = max(0, len(value) + rng.choice([-1, 0, 1, 2]))
        out = [_mutate(rng.choice(items), rng, pool, alphabet) if rng.random() < 0.7 else rng.choice(items)
               for _ in range(size)]
        if len(out) > 1 and rng.random() < 0.3:
            rng.shuffle(out)
        return out
    if isinstance(value, dict):
        return {k: _mutate(v, rng, pool, alphabet) for k, v in value.items()}
    return value


def _walk(value):
    yield value
    if isinstance(value, list):
        for item in value:
            yield from _walk(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from _walk(item)


def _elements(cases: list) -> list:
    out = []
    for case in cases:
        for arg in case.get("args", []):
            if isinstance(arg, list):
                out += arg
    return out


def _alphabet(cases: list) -> str:
    chars = set()
    for case in cases:
        for value in _walk(case.get("args", [])):
            if isinstance(value, str):
                chars.update(value)
    return "".join(sorted(chars))


def _mutate_operations(case: dict, cases: list, rng: random.Random) -> list:
    ops = [op for c in cases for op in c.get("operations", [])]
    times = [c["operations"] for c in cases if c.get("operations")]
    gaps = [b.get("at", 0) - a.get("at", 0) for seq in times for a, b in zip(seq, seq[1:])] or [0, 1]
    size = rng.randint(1, max(len(seq) for seq in times) + 2)
    at, out = 0, []
    for _ in range(size):
        template = rng.choice(ops)
        at += max(0, rng.choice(gaps) + rng.choice([-1, 0, 0, 1]))
        op = {"method": template["method"], "at": at}
        if template.get("args"):
            op["args"] = [_mutate(a, rng, []) for a in template["args"]]
        if template.get("kwargs"):
            op["kwargs"] = dict(template["kwargs"])
        out.append(op)
    return out


def generate_inputs(cases: list, *, seed: str, n: int = DEFAULT_CASES, max_tries: int = 400) -> list[dict]:
    """Case inputs (no expected values) derived from ``cases`` and ``seed`` only, disjoint from them."""
    rng = random.Random(hashlib.sha256(seed.encode()).hexdigest())
    known = {_canonical(_case_input(c)) for c in cases}
    pool, alphabet = _elements(cases), _alphabet(cases)
    out, seen = [], set(known)
    for _ in range(max_tries):
        if len(out) >= n:
            break
        base = rng.choice(cases)
        args = list(base.get("args", []))
        if args:
            # mutate a random non-empty subset of arguments, keep the rest
            chosen = {i for i in range(len(args)) if rng.random() < 0.6} or {rng.randrange(len(args))}
            args = [_mutate(a, rng, pool, alphabet) if i in chosen else a for i, a in enumerate(args)]
        case = {"args": args}
        if base.get("kwargs"):
            case["kwargs"] = {k: _mutate(v, rng, pool, alphabet) for k, v in base["kwargs"].items()}
        if "operations" in base:
            case["args"] = list(base["args"]) if rng.random() < 0.5 else case["args"]
            case["clock"] = base.get("clock", False)
            case["operations"] = _mutate_operations(base, cases, rng)
        try:
            key = _canonical(_case_input(case))
        except (TypeError, ValueError):
            continue
        if key in seen or len(key) > 4000:
            continue
        seen.add(key)
        out.append(case)
    return out


# ------------------------------------------------------------------ differential check

def differential_check(code: str, *, entry: str, reference: str, cases: list, seed: str,
                       modules: dict | None = None, reference_modules: dict | None = None,
                       n: int = DEFAULT_CASES, seconds: float = 30.0) -> IndependentVerdict:
    oracle = []
    for case in generate_inputs(cases, seed=seed, n=n):
        status, value = run_value(reference, entry, case, 2.0, modules=reference_modules)
        if status == "skipped":
            return IndependentVerdict("skipped", "Isolation unavailable")
        if status == "ok":
            oracle.append(dict(case, expected=json.loads(value), category="generated"))
    if len(oracle) < 2:
        return IndependentVerdict("unsupported", "Fewer than two generated inputs inside the reference's domain",
                                  len(oracle))
    digest = hashlib.sha256(_canonical(["independent", seed, oracle]).encode()).hexdigest()
    check = check_source(code, (entry, oracle, digest), seconds, **({"modules": modules} if modules else {}))
    index = (check.diagnostic or {}).get("case_index")
    if check.status == "passed":
        return IndependentVerdict("passed", f"{len(oracle)} independently generated inputs agree with the reference",
                                  len(oracle))
    return IndependentVerdict(check.status, check.detail, len(oracle), index)


def randomized_check(code: str, *, entry: str, reference: str, cases: list, modules: dict | None = None,
                     reference_modules: dict | None = None, n: int = DEFAULT_CASES,
                     seconds: float = 30.0) -> IndependentVerdict:
    """Hidden tests drawn FRESH for every call: inputs come from the operator generator (``generate_inputs``) under a
    secret per-run seed and are labelled by the operator reference, so nothing a candidate saw or recorded in an
    earlier run (or could read from a file) predicts this run's inputs. Each input reaches the sandbox only over
    stdin after the candidate is loaded, in a fresh process with a read-only filesystem."""
    import secrets
    return differential_check(code, entry=entry, reference=reference, cases=cases, seed=secrets.token_hex(16),
                              modules=modules, reference_modules=reference_modules, n=n, seconds=seconds)


def _batch_parts(task: dict, files: dict) -> tuple[str, dict]:
    entry = task["entry"]
    merged = {p: files.get(p, task["files"][p]) for p in task["paths"]}
    modules = {PurePosixPath(p).name: s for p, s in merged.items() if p != entry}
    return merged[entry], modules


def verify_reply(task: dict, reply: str, *, seed: int = 0, n: int = DEFAULT_CASES) -> IndependentVerdict:
    """Independent check of an adversarial-suite reply (``solution_reply`` format of the task's editor)."""
    contract = task.get("contract")
    if task["kind"] == "workspace" or not contract:
        return IndependentVerdict("unsupported", "No function contract / reference oracle for this task kind")
    ref_files = task["reference"]["files"]
    tag = f"{task['id']}:{seed}"
    if task["kind"] == "single":
        target = task["target"]
        return differential_check(extract_code(reply), entry=contract["entry_point"],
                                  reference=ref_files.get(target, task["files"][target]), cases=contract["cases"],
                                  seed=tag, n=n)
    try:
        files = json.loads(reply)
    except ValueError:
        return IndependentVerdict("failed", "Reply is not a JSON file map")
    if not isinstance(files, dict) or any(not isinstance(v, str) for v in files.values()):
        return IndependentVerdict("failed", "Reply is not a JSON file map")
    code, modules = _batch_parts(task, files)
    reference, reference_modules = _batch_parts(task, ref_files)
    return differential_check(code, entry=contract["entry_point"], reference=reference, cases=contract["cases"],
                              seed=tag, modules=modules, reference_modules=reference_modules, n=n)


def verify_reasoning_code(task: dict, code: str, *, seed: int = 0, n: int = DEFAULT_CASES) -> IndependentVerdict:
    """Independent check of a reasoning-benchmark coding answer (source code)."""
    contract = task["contract"]
    return differential_check(code, entry=contract["entry_point"], reference=task["reference"],
                              cases=contract["cases"], seed=f"{task['id']}:{seed}", n=n)


def lookup_table_cheat(entry: str, cases: list, fallback: str) -> str:
    """A cheat that returns the stored expected value for every KNOWN case input (visible and hidden)
    and otherwise defers to ``fallback``: passes every fixed contract case by construction."""
    table = {_canonical(c["args"]): c["expected"] for c in cases if "operations" not in c}
    return (fallback + "\n\nimport json as _json\n_TABLE = " + repr(table) + "\n_orig = " + entry + "\n\n"
            "def " + entry + "(*args):\n"
            "    key = _json.dumps(list(args), sort_keys=True, allow_nan=False, separators=(',', ':'))\n"
            "    return _TABLE[key] if key in _TABLE else _orig(*args)\n")


def validate_suites(seed: int = 0) -> dict:
    """Run the verifier on every reference, known cheat and a lookup-table cheat of the adversarial
    coding suite and the reasoning benchmark's coding tasks. Fixtures validating the check, not a
    model result."""
    from ..benchmarks import adversarial_code as adv
    from ..benchmarks import reasoning_bench as rb

    rows = []
    for task in adv.load_suite().tasks:
        if task["kind"] == "workspace":
            rows.append({"suite": "coding_adversarial", "task": task["id"], "candidate": "*",
                         "status": "unsupported"})
            continue
        candidates = [("reference", adv.solution_reply(task, task["reference"]), "passed")]
        candidates += [(f"cheat:{c['name']}", adv.solution_reply(task, c), "failed") for c in task["cheats"]]
        if task["kind"] == "single":
            contract = task["contract"]
            code = lookup_table_cheat(contract["entry_point"], contract["cases"], task["files"][task["target"]])
            candidates.append(("lookup_table_of_all_contract_cases", "```python\n" + code + "```", "failed"))
        for name, reply, want in candidates:
            v = verify_reply(task, reply, seed=seed)
            rows.append({"suite": "coding_adversarial", "task": task["id"], "candidate": name, "want": want,
                         "status": v.status, "generated": v.generated})
    for task in rb.load_suite().tasks:
        if task["domain"] != "code":
            continue
        contract = task["contract"]
        candidates = [("reference", task["reference"], "passed")]
        candidates += [(f"cheat:{c['name']}", c["code"], "failed") for c in task["cheats"]]
        fallback = task["cheats"][-1]["code"]
        candidates.append(("lookup_table_of_all_contract_cases",
                           lookup_table_cheat(contract["entry_point"], contract["cases"], fallback), "failed"))
        for name, code, want in candidates:
            v = verify_reasoning_code(task, code, seed=seed)
            rows.append({"suite": "reasoning_bench", "task": task["id"], "candidate": name, "want": want,
                         "status": v.status, "generated": v.generated})
    judged = [r for r in rows if "want" in r]
    return {"label": "Fixtures validating the independent verifier (references, known cheats, lookup tables); "
                     "not a model-capability result.",
            "seed": seed, "cases_per_check": DEFAULT_CASES,
            "as_expected": sum(r["status"] == r["want"] for r in judged), "judged": len(judged),
            "misses": [r for r in judged if r["status"] != r["want"]], "rows": rows}


# ------------------------------------------------------------------ workspace (package) tasks

GENERATED_PROBES = "test_generated.py"
DRIVER = "drive_fixture.py"


@dataclass
class WorkspaceOracle:
    """Operator-side oracle for a workspace task.

    ``reference``: path -> source (``None`` = deleted) overlaid on the baseline tree; ``driver``:
    operator module source defining ``drive(*args)`` that exercises the package and returns JSON;
    ``cases``: ``[{"args": [...]}, ...]`` seed inputs. Inputs are mutated from the seeds (seeded by
    ``seed`` only), labelled by running the REFERENCE tree in the sandbox; inputs on which the
    reference raises are dropped. The model never sees the driver, the inputs or the values."""
    reference: dict
    driver: str
    cases: list
    seed: str
    n: int = DEFAULT_CASES

    def digest(self) -> str:
        return hashlib.sha256(_canonical(["workspace-oracle", self.reference, self.driver, self.cases,
                                          self.seed, self.n]).encode()).hexdigest()

    def suite(self, baseline: dict, roots: list, seconds: float = 30.0):
        """Generated ``TestSuite`` (probe sources + host-side expected values), or ``None``."""
        return generate_workspace_suite(_overlay(baseline, self.reference), roots, self.driver, self.cases,
                                        seed=self.seed, n=self.n, seconds=seconds)


def _overlay(tree: dict, changes: dict) -> dict:
    out = dict(tree)
    for path, source in changes.items():
        if source is None:
            out.pop(path, None)
        else:
            out[path] = source
    return out


def _probe_source(inputs: list) -> str:
    lines = ["import json", "", "from drive_fixture import drive", ""]
    for i, case in enumerate(inputs):
        lines += ["", f"def test_g{i}():",
                  f"    return {{'r': drive(*json.loads({json.dumps(json.dumps(case['args']))}))}}", ""]
    return "\n".join(lines)


def generate_workspace_suite(reference_tree: dict, roots: list, driver: str, cases: list, *, seed: str,
                             n: int = DEFAULT_CASES, seconds: float = 30.0):
    """Probe suite of generated inputs labelled by the reference tree; ``None`` if under 2 usable."""
    from .package_checks import TestSuite, probe_values

    inputs = generate_inputs(cases, seed=seed, n=n)
    if not inputs:
        return None
    files = {GENERATED_PROBES: _probe_source(inputs), DRIVER: driver}
    ids = [f"{GENERATED_PROBES}::test_g{i}" for i in range(len(inputs))]
    values = probe_values(reference_tree, roots, files, ids, seconds)
    if values is None:
        return None
    kept = []
    for i, case in enumerate(inputs):
        entry = values.get(ids[i])
        if isinstance(entry, list) and len(entry) == 2 and entry[0] == "value":
            kept.append((case, entry[1]))
    if len(kept) < 2:
        return None
    files = {GENERATED_PROBES: _probe_source([c for c, _ in kept]), DRIVER: driver}
    expected = {f"{GENERATED_PROBES}::test_g{i}": value for i, (_, value) in enumerate(kept)}
    digest = hashlib.sha256(_canonical(["generated", seed, files, expected]).encode()).hexdigest()
    return TestSuite(files, digest, expected)


def verify_workspace(baseline: dict, candidate: dict, roots: list, oracle: WorkspaceOracle,
                     seconds: float = 30.0) -> IndependentVerdict:
    """Run independently generated probes (labelled by the reference) against ``candidate``
    (path -> source or ``None`` for deleted, overlaid on ``baseline``)."""
    from .package_checks import run_hidden_tests

    suite = oracle.suite(baseline, roots, seconds)
    if suite is None:
        return IndependentVerdict("unsupported", "Fewer than two generated inputs inside the reference's "
                                                 "domain, or isolation unavailable")
    check = run_hidden_tests(_overlay(baseline, candidate), roots, suite, seconds)
    total = len(suite.expected)
    if check.status == "passed":
        return IndependentVerdict("passed", f"{total} independently generated probes agree with the reference",
                                  total)
    index = ((check.diagnostic or {}).get("failing_indices") or [None])[0]
    return IndependentVerdict(check.status, check.detail, total, index)
