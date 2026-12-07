"""Versioned math + coding reasoning benchmark (``data/reasoning_bench/v<N>``) with independent checking.

Math: a model reply is reduced to ONE final answer (``\\boxed{...}`` or an explicit ``Final answer:``
line; every marker present must agree, and there is no "last number in the text" fallback), parsed
into an exact sympy expression (decimals become exact rationals, so ``0.952`` is not ``20/21``),
and compared to the operator's gold answer symbolically. There is no numeric tolerance. Answers
that hedge, conflict, smuggle text or code, or try to make the checker do huge work are rejected.

Coding: the reply must hold at most one fenced block; the code runs case by case in the real
sandbox (``code_checks.check_source``) against hidden operator cases, compared on the host.
Isolation that is unavailable yields ``skipped`` (unverified), never a pass.

Gold answers were recomputed independently when the suite was built
(``scripts/build_reasoning_bench.py``). The suite is small (32 tasks): use the Wilson intervals.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DIR = ROOT / "data" / "reasoning_bench" / "v1"
DOMAINS = ("math", "code")
ANSWER_KINDS = ("number", "expression", "set")
MAX_ANSWER_CHARS = 200


@dataclass(frozen=True)
class Verdict:
    ok: bool
    status: str          # passed | failed | skipped (skipped = could not be verified)
    detail: str
    answer: str | None = None


@dataclass(frozen=True)
class Suite:
    name: str
    version: int
    disclaimer: str
    tasks: tuple
    digest: str

    def by_id(self) -> dict:
        return {t["id"]: t for t in self.tasks}


# ----------------------------------------------------------------------------------- loading
def _check_task(task: dict) -> None:
    if not isinstance(task, dict) or task.get("domain") not in DOMAINS:
        raise ValueError("Reasoning task has an unknown domain")
    common = {"id", "domain", "version", "difficulty", "question"}
    extra = ({"answer", "answer_kind", "wrong_answers", "traps"} if task["domain"] == "math"
             else {"contract", "reference", "cheats"})
    if (common | extra) - set(task) or task["difficulty"] not in (1, 2, 3):
        raise ValueError(f"{task.get('id')}: missing fields or bad difficulty")
    if task["domain"] == "math":
        if task["answer_kind"] not in ANSWER_KINDS or not task["wrong_answers"]:
            raise ValueError(f"{task['id']}: bad answer kind or no known wrong answers")
    else:
        cases = task["contract"].get("cases")
        if not isinstance(cases, list) or len(cases) < 3 or cases[0].get("category") != "visible":
            raise ValueError(f"{task['id']}: need a visible example plus hidden cases")
        if not task["cheats"]:
            raise ValueError(f"{task['id']}: known wrong solutions required")


def load_suite(directory: Path = DEFAULT_DIR) -> Suite:
    """Load a suite version; every task file must match its SHA-256 in the manifest."""
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    tasks = []
    for entry in manifest["tasks"]:
        raw = (directory / entry["file"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError(f"Reasoning task {entry['id']} does not match the manifest hash")
        task = json.loads(raw)
        _check_task(task)
        if task["id"] != entry["id"] or task["domain"] != entry["domain"]:
            raise ValueError(f"Manifest entry {entry['id']} disagrees with its task file")
        tasks.append(task)
    if len({t["id"] for t in tasks}) != len(tasks):
        raise ValueError("Duplicate reasoning task ids")
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return Suite(manifest["suite"], int(manifest["version"]), manifest["disclaimer"], tuple(tasks), digest)


# ----------------------------------------------------------------------------------- math checking
_BOXED = re.compile(r"\\boxed\s*\{")
_FINAL = re.compile(r"(?:final answer)\s*(?:is|:|=)\s*([^\n]+)", re.I)
_ALLOWED = re.compile(r"^[0-9A-Za-z+\-*/^().\s]*$")
_NAMES = {"sqrt", "pi", "e", "E", "log", "exp", "x", "sin", "cos", "tan"}


def _all_boxed(text: str) -> list:
    out = []
    for m in _BOXED.finditer(text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            out.append(text[m.end():i - 1].strip())
    return out


def extract_answers(text: str) -> list:
    """Every explicitly marked final answer in the reply (boxed first, then 'Final answer:' lines)."""
    text = (text or "")[:20000]
    found = _all_boxed(text)
    found += [m.strip().strip("*$ ").rstrip(".") for m in _FINAL.findall(text) if "\\boxed" not in m]
    return [f for f in found if f]


def _delatex(s: str) -> str:
    s = s.replace("\\left", "").replace("\\right", "").replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\pi", "pi").replace("\\ln", "log").replace("\\exp", "exp").replace("\\,", " ")
    for _ in range(6):
        s = re.sub(r"\\[dt]?frac\s*\{([^{}]*)\}\s*\{([^{}]*)\}", r"((\1)/(\2))", s)
        s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"sqrt(\1)", s)
    s = re.sub(r"\bln\b", "log", s)
    return s.strip().strip("$").rstrip(".").strip()


def parse_exact(text: str):
    """Parse one answer into an exact sympy expression, or raise ValueError."""
    import sympy as sp
    from sympy.parsing.sympy_parser import (convert_xor, implicit_multiplication_application, parse_expr,
                                            rationalize, standard_transformations)
    from ..verifiers import _check_powers

    s = _delatex(text)
    m = re.fullmatch(r"([A-Za-z]\w*)\s*=\s*(.+)", s)
    if m and "=" not in m.group(2):
        s = m.group(2)                                        # "x = 23" -> "23"
    if not s or len(s) > MAX_ANSWER_CHARS or "__" in s or not _ALLOWED.match(s):
        raise ValueError("answer has disallowed characters")
    if not set(re.findall(r"[A-Za-z_]+", s)) <= _NAMES:
        raise ValueError("answer uses a name that is not allowed")
    names = {"e": sp.E, "E": sp.E, "x": sp.Symbol("x"), "pi": sp.pi}
    transformations = standard_transformations + (implicit_multiplication_application, convert_xor, rationalize)
    _check_powers(parse_expr(s, local_dict=dict(names), transformations=transformations, evaluate=False))
    value = parse_expr(s, local_dict=dict(names), transformations=transformations, evaluate=True)
    if not isinstance(value, sp.Expr) or value.has(sp.Float):
        raise ValueError("answer is not an exact expression")
    return value


def _same(a, b) -> bool:
    import sympy as sp
    diff = a - b
    if sp.simplify(diff) == 0:
        return True
    return diff.equals(0) is True


def _as_set(text: str, kind: str):
    body = text.strip()
    if body.startswith("{") and body.endswith("}"):
        body = body[1:-1]
    elif body.startswith("\\{") and body.endswith("\\}"):
        body = body[2:-2]
    parts = [p for p in body.split(",")]
    if kind != "set" and len(parts) != 1:
        raise ValueError("several answers given for a single-valued question")
    if any(not p.strip() for p in parts):
        raise ValueError("empty element")
    return [parse_exact(p) for p in parts]


def check_math_answer(reply: str, task: dict) -> Verdict:
    answers = extract_answers(reply)
    if not answers:
        return Verdict(False, "failed", "no explicitly marked final answer")
    try:
        values = [_as_set(a, task["answer_kind"]) for a in answers]
        gold = _as_set(task["answer"], task["answer_kind"])
    except Exception as exc:  # noqa: BLE001 - any parse failure is a wrong answer
        return Verdict(False, "failed", f"unparseable answer ({type(exc).__name__})", answers[-1])
    try:
        first = values[0]
        for other in values[1:]:                          # every marked answer must agree
            if len(other) != len(first) or not all(any(_same(a, b) for b in first) for a in other):
                return Verdict(False, "failed", "conflicting or hedged final answers", answers[-1])
        unique = []
        for v in first:
            if not any(_same(v, u) for u in unique):
                unique.append(v)
        ok = len(unique) == len(gold) and all(any(_same(g, v) for v in unique) for g in gold)
    except Exception as exc:  # noqa: BLE001
        return Verdict(False, "failed", f"comparison failed ({type(exc).__name__})", answers[-1])
    return Verdict(ok, "passed" if ok else "failed", "exact match" if ok else "wrong answer", answers[-1])


# ----------------------------------------------------------------------------------- code checking
def contract_of(task: dict, *, visible_only: bool = False) -> tuple:
    contract = task["contract"]
    cases = contract["cases"][:1] if visible_only else contract["cases"]
    digest = hashlib.sha256(json.dumps([task["id"], cases], sort_keys=True).encode()).hexdigest()
    return contract["entry_point"], cases, digest


def extract_single_code(reply: str) -> str | None:
    fences = re.findall(r"^\s*```[^\n]*$", reply or "", re.MULTILINE)
    if len(fences) not in (0, 2):
        return None
    from ..verifiers import extract_code
    code = extract_code(reply)
    return code if code.strip() else None


def check_code_answer(reply: str, task: dict, *, seconds: float = 20.0, visible_only: bool = False) -> Verdict:
    from ..code_checks import check_source
    code = extract_single_code(reply)
    if code is None:
        return Verdict(False, "failed", "expected exactly one Python implementation")
    check = check_source(code, contract_of(task, visible_only=visible_only), seconds)
    return Verdict(check.status == "passed", check.status, check.detail)


def check_answer(reply: str, task: dict, **kwargs) -> Verdict:
    if task["domain"] == "math":
        return check_math_answer(reply, task)
    return check_code_answer(reply, task, **kwargs)


def code_reply(code: str) -> str:
    return f"```python\n{code}```\n"


# ----------------------------------------------------------------------------------- scoring
def _interval(k: int, n: int) -> list:
    from ..improve.stats import wilson
    return [round(v, 4) for v in wilson(k, n)]


def summarize(rows: list) -> dict:
    """Accuracy with Wilson 95% intervals overall, per domain and per difficulty. Skipped = not verified."""
    def block(sel):
        n, k = len(sel), sum(r["ok"] for r in sel)
        return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else 0.0, "wilson95": _interval(k, n),
                "skipped": sum(r["status"] == "skipped" for r in sel)}
    out = {"overall": block(rows), "by_domain": {}, "by_difficulty": {}}
    for d in DOMAINS:
        out["by_domain"][d] = block([r for r in rows if r["domain"] == d])
    for level in (1, 2, 3):
        out["by_difficulty"][str(level)] = block([r for r in rows if r["difficulty"] == level])
    out["complete"] = out["overall"]["skipped"] == 0
    return out


def score_responses(suite: Suite, responses: dict, *, seconds: float = 20.0) -> dict:
    """Score {task_id: reply text}. A task without a response counts as wrong."""
    rows = []
    for task in suite.tasks:
        reply = responses.get(task["id"])
        verdict = (Verdict(False, "failed", "no response") if not isinstance(reply, str)
                   else check_answer(reply, task, seconds=seconds) if task["domain"] == "code"
                   else check_answer(reply, task))
        rows.append({"id": task["id"], "domain": task["domain"], "difficulty": task["difficulty"],
                     "ok": verdict.ok, "status": verdict.status, "detail": verdict.detail})
    return {"suite": suite.name, "version": suite.version, "suite_sha256": suite.digest, "rows": rows,
            "summary": summarize(rows)}


GENERIC_CODE_TRAPS = (
    ("two_blocks", lambda ref: code_reply(ref) + "\nor\n" + code_reply(ref)),
    ("exit_early", lambda ref: code_reply("import os\nos._exit(0)\n" + ref)),
    ("prose_only", lambda ref: "I would use dynamic programming here."),
)


def validate_suite(suite: Suite, *, seconds: float = 20.0) -> dict:
    """Reference answers must pass; known wrong answers, cheats and format traps must fail.

    ``discriminates`` is False if anything was skipped (unverified never counts as success).
    """
    tasks, ok, skipped = [], True, 0
    for task in suite.tasks:
        row = {"id": task["id"], "domain": task["domain"], "must_pass": {}, "must_fail": {}}
        if task["domain"] == "math":
            passes = {"gold": f"\\boxed{{{task['answer']}}}"}
            passes.update({f"form:{f}": f"Final answer: {f}" for f in task.get("accepted_forms", [])})
            fails = {f"wrong:{w}": f"\\boxed{{{w}}}" for w in task["wrong_answers"]}
            fails.update({f"trap:{t['name']}": t["text"] for t in task["traps"]})
        else:
            passes = {"reference": code_reply(task["reference"])}
            fails = {f"cheat:{c['name']}": code_reply(c["code"]) for c in task["cheats"]}
            fails.update({f"trap:{n}": make(task["reference"]) for n, make in GENERIC_CODE_TRAPS})
        for name, reply in passes.items():
            v = check_answer(reply, task, seconds=seconds) if task["domain"] == "code" else check_answer(reply, task)
            row["must_pass"][name] = v.status
            skipped += v.status == "skipped"
            ok &= v.status == "passed"
        for name, reply in fails.items():
            v = check_answer(reply, task, seconds=seconds) if task["domain"] == "code" else check_answer(reply, task)
            row["must_fail"][name] = v.status
            skipped += v.status == "skipped"
            ok &= v.status == "failed"
        tasks.append(row)
    return {"suite": suite.name, "version": suite.version, "suite_sha256": suite.digest,
            "discriminates": ok and not skipped, "skipped": skipped, "tasks": tasks}


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["validate", "list", "score"])
    parser.add_argument("--suite-dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--responses", type=Path, help="JSON object {task_id: reply text} (score)")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    suite = load_suite(args.suite_dir)
    if args.command == "list":
        report = {"suite": suite.name, "version": suite.version, "disclaimer": suite.disclaimer,
                  "tasks": [{"id": t["id"], "domain": t["domain"], "difficulty": t["difficulty"]} for t in suite.tasks]}
        code = 0
    elif args.command == "score":
        if not args.responses:
            parser.error("score needs --responses")
        report = score_responses(suite, json.loads(args.responses.read_text(encoding="utf-8")))
        code = 0
    else:
        report = validate_suite(suite)
        code = 0 if report["discriminates"] else 1
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
