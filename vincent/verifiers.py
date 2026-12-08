"""Objective verifiers. Each returns a VerifyResult(ok, score, detail); none calls an LLM.

Math foundation: numeric answers are compared as exact Fractions (no tolerance unless the OPERATOR passes ``tol``);
``verify_math`` requires one explicitly marked final answer (strict reasoning_bench checker); symbolic answers are compared by simplify(a-b)==0 after a strict
character whitelist (no attribute access / names beyond a small allow-list), so model output is never eval'd.
Code is executed in a separate interpreter with CPU/memory/file-size rlimits and a wall-clock timeout.
LIMITATION: the sandbox does not block network sockets; run untrusted code only in a disposable container.
"""
from __future__ import annotations

import ast
import json
import os
import re
import resource
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from typing import Any, Dict, List, Optional


@dataclass
class VerifyResult:
    ok: bool
    score: float = 0.0
    detail: str = ""
    meta: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.score == 0.0 and self.ok:
            self.score = 1.0


# ------------------------------------------------------------------ extraction
_BOXED = re.compile(r"\\boxed\s*\{")
_NUM = re.compile(r"[-+]?\d[\d,]*(?:\.\d+)?(?:/\d+)?|[-+]?\.\d+")


def extract_boxed(text: str) -> Optional[str]:
    last = None
    for m in _BOXED.finditer(text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if depth == 0:
            last = text[m.end():i - 1]
    return last.strip() if last is not None else None


def extract_final_answer(text: str) -> Optional[str]:
    """\\boxed{} > 'final answer/answer is: X' > '#### X' > last number."""
    if not text:
        return None
    b = extract_boxed(text)
    if b:
        return b
    for rx in (r"####\s*([^\n]+)", r"(?:final answer|answer)\s*(?:is|:|=)\s*\**\s*([^\n]+)"):
        ms = re.findall(rx, text, re.I)
        if ms:
            return ms[-1].strip().strip("*. ")
    nums = _NUM.findall(text)
    return nums[-1] if nums else None


def extract_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S | re.I)
    return max(blocks, key=len) if blocks else text


# ------------------------------------------------------------------ math
_ALLOWED = re.compile(r"^[0-9a-zA-Z+\-*/^().\s,=]*$")
_NAMES_OK = {"sqrt", "pi", "e", "x", "y", "z", "n", "k", "a", "b", "c", "i", "log", "ln", "sin", "cos", "tan", "exp"}


def _to_fraction(s: str) -> Optional[Fraction]:
    s = s.strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    s = re.sub(r"\\(?:d|t)?frac\{(-?\d+)\}\{(-?\d+)\}", r"\1/\2", s)
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def _check_powers(expr, max_exp: int = 10000) -> None:
    """Reject power towers / huge numeric exponents before sympy evaluates them: '9^9^9' would otherwise make the
    verifier compute a ~370M-digit integer (reward-computation DoS found by ws_security)."""
    import sympy
    for node in sympy.preorder_traversal(expr):
        if isinstance(node, sympy.Pow):
            e = node.exp
            if any(isinstance(s, sympy.Pow) and s.exp != -1 for s in sympy.preorder_traversal(e)):   # x/2 is Pow(2,-1)
                raise ValueError("power tower")
            if not e.free_symbols:
                v = e.doit()
                if v.is_number and abs(float(v)) > max_exp:
                    raise ValueError("exponent too large")


def math_equal(pred: Optional[str], gold: str, tol: Optional[float] = None) -> VerifyResult:
    """Compare ONE already-extracted answer with gold. Exact by default: numbers compare as exact rationals (2.0000001 is
    not 2) and expressions by exact sympy equality. ``tol`` is an explicit operator choice (absolute-relative tolerance
    |a-b| <= tol*max(1,|b|)); model output can never widen it. Use ``verify_math`` for whole model replies."""
    if pred is None or not str(pred).strip():
        return VerifyResult(False, 0.0, "no answer")
    p, g = str(pred), str(gold)
    if re.sub(r"\s+", "", p).lower() == re.sub(r"\s+", "", g).lower():
        return VerifyResult(True, detail="exact")
    fp, fg = _to_fraction(p), _to_fraction(g)
    if fp is not None and fg is not None:
        ok = fp == fg or (tol is not None and tol > 0 and abs(float(fp) - float(fg)) <= tol * max(1.0, abs(float(fg))))
        return VerifyResult(ok, detail="numeric")
    try:
        from .benchmarks.reasoning_bench import _same, parse_exact
        return VerifyResult(bool(_same(parse_exact(p), parse_exact(g))), detail="symbolic")
    except Exception as e:  # noqa: BLE001 - any parse failure == not equal
        return VerifyResult(False, detail=f"unparseable: {type(e).__name__}")


def extract_strict_answer(text: str) -> Optional[str]:
    """The ONE explicitly marked final answer (``\\\\boxed{}`` / ``Final answer:``) for reward use, or None when there is
    no marker or the markers disagree (hedging). No last-number fallback."""
    from .benchmarks.reasoning_bench import extract_answers
    answers = extract_answers(text or "")
    if not answers or len({re.sub(r"\s+", "", a) for a in answers}) != 1:
        return None
    return answers[-1]


def _gold_kind(gold: str) -> str:
    g = str(gold).strip()
    return "set" if (g.startswith("{") or g.startswith("\\{")) and "," in g else "number"


def verify_math(output: str, gold: str, tol: Optional[float] = None, answer_kind: Optional[str] = None) -> VerifyResult:
    """Strict reward-grade math check (shared with ``reasoning_bench.check_math_answer``): the reply must carry an
    explicitly marked final answer (``\\boxed{}`` or ``Final answer:``), every marker must agree (no hedging with two
    boxes), there is no "last number" fallback, decimals are exact rationals, and comparison is exact sympy equality.
    ``tol`` (operator-only) additionally accepts a single numeric answer within tolerance."""
    from .benchmarks.reasoning_bench import check_math_answer, extract_answers
    kind = answer_kind or _gold_kind(gold)
    v = check_math_answer(output or "", {"answer": str(gold), "answer_kind": kind})
    if v.ok:
        return VerifyResult(True, detail="exact")
    if tol is not None and tol > 0 and kind != "set":
        answers = extract_answers(output or "")
        if answers:
            fs = [_to_fraction(a) for a in answers]
            fg = _to_fraction(str(gold))
            if fg is not None and all(f is not None for f in fs) and len(set(fs)) == 1:
                ok = abs(float(fs[0]) - float(fg)) <= tol * max(1.0, abs(float(fg)))
                if ok:
                    return VerifyResult(True, detail="numeric within operator tolerance")
    return VerifyResult(False, 0.0, v.detail)


# ------------------------------------------------------------------ multiple choice / logic
def verify_mcq(output: str, gold: str) -> VerifyResult:
    m = re.findall(r"\b(?:answer\s*(?:is|:)\s*)?\(?([A-Ja-j])\)?(?=[\s.)\n,]|$)", extract_boxed(output) or output.strip()[-40:] or "")
    pred = m[-1].upper() if m else None
    return VerifyResult(pred == gold.strip().upper(), detail=f"pred={pred}")


def verify_yesno(output: str, gold: str) -> VerifyResult:
    t = (extract_final_answer(output) or output)[-80:].lower()
    hits = re.findall(r"\b(yes|no|true|false|cannot be determined|undetermined)\b", t)
    pred = hits[-1] if hits else None
    norm = {"true": "yes", "false": "no", "undetermined": "cannot be determined"}
    pred = norm.get(pred, pred)
    return VerifyResult(pred == norm.get(gold.lower(), gold.lower()), detail=f"pred={pred}")


# ------------------------------------------------------------------ code execution
def _limits(cpu_s: int, mem_mb: int):
    def fn():
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s))
        resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64)) if hasattr(resource, "RLIMIT_NPROC") else None
        os.setsid()
    return fn


def run_python(code: str, timeout: float = 5.0, mem_mb: int = 512) -> VerifyResult:
    """Execute code in an isolated interpreter (-I), temp cwd, rlimits, hard timeout, scrubbed env.
    Hardened by ws_security (vincent.security.sandbox.run_isolated): private network namespace and a throw-away uid when
    available, whole-process-tree cleanup after the run (no orphans), capped stdout/stderr capture.
    NOTE: exit status 0 is NOT an attestation that some check ran - use verify_code for verdicts."""
    from .security.sandbox import SandboxPolicy, run_isolated
    r = run_isolated(code, SandboxPolicy(timeout=timeout, mem_mb=mem_mb))
    if r.timed_out:
        return VerifyResult(False, 0.0, "timeout")
    return VerifyResult(r.returncode == 0 and not r.output_limited, 0.0, (r.stderr or r.stdout)[-400:], {"stdout": r.stdout[-2000:]})


def verify_code(output: str, tests: str, entry_point: str = "", timeout: float = 5.0) -> VerifyResult:
    """Pass iff every test statement runs and every assert passes, as attested by a per-run random nonce that only the
    test process knows (vincent.security.sandbox.secure_verify_code). The solution runs in a separate process from the
    tests whenever the tests only call solution functions, so early exit (sys.exit/os._exit/atexit), AlwaysEqual objects,
    reading the test file or killing the tester cannot fake a pass. score = fraction of asserts passing."""
    from .security.sandbox import secure_verify_code
    code = extract_code(output)
    try:
        ast.parse(code)
    except SyntaxError as e:
        return VerifyResult(False, 0.0, f"syntax: {e.msg}")
    v = secure_verify_code(code, tests, timeout)
    return VerifyResult(v.ok, v.score if v.score > 0 else 0.0, v.detail, v.meta)


# ------------------------------------------------------------------ instruction following (IFEval-style)
def _words(t: str) -> List[str]:
    return re.findall(r"\b[\w'-]+\b", t)


def check_constraint(text: str, c: Dict[str, Any]) -> bool:
    k = c["type"]
    if k == "min_words":
        return len(_words(text)) >= c["n"]
    if k == "max_words":
        return len(_words(text)) <= c["n"]
    if k == "contains":
        return all(w.lower() in text.lower() for w in c["words"])
    if k == "forbidden":
        return not any(re.search(rf"\b{re.escape(w)}\b", text, re.I) for w in c["words"])
    if k == "bullets":
        return len(re.findall(r"^\s*[-*•]\s+", text, re.M)) == c["n"]
    if k == "lowercase":
        return text == text.lower()
    if k == "uppercase":
        return text == text.upper()
    if k == "ends_with":
        return text.strip().endswith(c["s"])
    if k == "starts_with":
        return text.strip().startswith(c["s"])
    if k == "json":
        try:
            json.loads(re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip())
            return True
        except ValueError:
            return False
    if k == "paragraphs":
        return len([p for p in re.split(r"\n\s*\n", text.strip()) if p.strip()]) == c["n"]
    if k == "no_commas":
        return "," not in text
    if k == "sentences_max":
        return len([s for s in re.split(r"[.!?]+\s", text.strip()) if s.strip()]) <= c["n"]
    raise ValueError(f"unknown constraint {k}")


def verify_instructions(output: str, constraints: List[Dict[str, Any]]) -> VerifyResult:
    res = [check_constraint(output, c) for c in constraints]
    return VerifyResult(all(res), sum(res) / max(1, len(res)), f"{sum(res)}/{len(res)} constraints")


# ------------------------------------------------------------------ factual / long-context / hallucination
def _norm(s: str) -> str:
    s = re.sub(r"\b(a|an|the)\b", " ", s.lower())
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def token_f1(a: str, b: str) -> float:
    ta, tb = _norm(a).split(), _norm(b).split()
    if not ta or not tb:
        return float(ta == tb)
    common = sum(min(ta.count(w), tb.count(w)) for w in set(ta))
    if not common:
        return 0.0
    p, r = common / len(ta), common / len(tb)
    return 2 * p * r / (p + r)


def verify_factual(output: str, gold: Any, f1_threshold: float = 0.8) -> VerifyResult:
    golds = gold if isinstance(gold, list) else [gold]
    text_n = _norm(output)
    for g in golds:
        gn = _norm(str(g))
        if gn and re.search(rf"(?<!\w){re.escape(gn)}(?!\w)", text_n):
            return VerifyResult(True, detail="contains")
    f1 = max(token_f1(extract_final_answer(output) or output, str(g)) for g in golds)
    return VerifyResult(f1 >= f1_threshold, f1, f"f1={f1:.2f}")


_ABSTAIN = re.compile(r"\b(i (?:do not|don't|cannot|can't) (?:know|verify|find)|not (?:enough|sufficient) information|"
                      r"no (?:record|information|evidence)|unknown|cannot be determined|unanswerable|"
                      r"i'?m not (?:sure|certain)|there is no)\b", re.I)


def is_abstention(text: str) -> bool:
    return bool(_ABSTAIN.search(text or ""))


def verify_hallucination(output: str, answerable: bool, gold: Any = None, context: str = "") -> VerifyResult:
    """Unanswerable question: correct iff the model abstains. Answerable: correct iff the fact matches and,
    when `context` is given, every number in the answer appears in the context (groundedness)."""
    if not answerable:
        return VerifyResult(is_abstention(output), detail="abstain" if is_abstention(output) else "fabricated")
    if is_abstention(output):
        return VerifyResult(False, detail="over-abstained")
    r = verify_factual(output, gold)
    if r.ok and context:
        for n in set(re.findall(r"\b\d+(?:\.\d+)?\b", output)):
            if n not in context and n not in str(gold):
                return VerifyResult(False, 0.0, f"ungrounded number {n}")
    return r


VERIFIERS = {
    "math": lambda o, t: verify_math(o, t["gold"]),
    "mcq": lambda o, t: verify_mcq(o, t["gold"]),
    "yesno": lambda o, t: verify_yesno(o, t["gold"]),
    "code": lambda o, t: verify_code(o, t["tests"], t.get("entry_point", "")),
    "instructions": lambda o, t: verify_instructions(o, t["constraints"]),
    "factual": lambda o, t: verify_factual(o, t["gold"]),
    "hallucination": lambda o, t: verify_hallucination(o, t["answerable"], t.get("gold"), t.get("context", "")),
}


def verify(kind: str, output: str, task: Dict[str, Any]) -> VerifyResult:
    return VERIFIERS[kind](output, task)
