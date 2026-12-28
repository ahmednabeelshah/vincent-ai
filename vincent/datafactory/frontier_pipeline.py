"""Automated Frontier Dataset Generation, Sandboxed Verification, and Resumable Batching.

Supports:
1. Auditing existing JSONL batches (1-60+) across all schemas (1-20, 21-40, 41-60 Claude, 61+ canonical).
2. Unified training-loader compatibility (`normalize_frontier_record`, `load_frontier_examples`).
3. Generating advanced examples across 6 frontier domains:
   - mathematics, coding, scientific_research, neural_architecture, debugging, logical_reasoning
4. Secure sandboxed executable verification (AST allowlist, stripped builtins/imports,
   sanitized empty env, resource limits, no network/credentials/host filesystem access).
5. Deterministic + API-assisted auto-correction or fail-closed rejection of repetitive,
   elementary, and insufficiently verified examples.
6. Resumable generation from batch 61 toward 10,000,000 examples with fcntl locking,
   no-overwrite guards, and SQLite exact/structural deduplication.
7. Shared Inferaft API quota accounting via DailyTokenLedger (5M/day, 2M/5h rolling),
   using ONLY independently confirmed surplus capacity above autonomous coding's full allocation.
"""
from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import math
import os
import random
import re
import resource
import sqlite3
import subprocess
import time
from vincent.datafactory.os_sandbox import build_os_sandbox_command
import sys
import tempfile
import urllib.request
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

from vincent.external_coding.quota import DailyTokenLedger

FRONTIER_DOMAINS: Tuple[str, ...] = (
    "mathematics",
    "coding",
    "scientific_research",
    "neural_architecture",
    "debugging",
    "logical_reasoning",
)

BATCH_SIZE = 500
DEFAULT_START_BATCH = 61
TARGET_TOTAL_EXAMPLES = 10_000_000
MIN_SOLUTION_CHARS = 80
MIN_PROMPT_CHARS = 40
DEFAULT_STRUCTURAL_REUSE_LIMIT = 30
INFERAFT_BASE_URL = "https://inferaft.com/v1"
DEEPSEEK_MODEL = "deepseek-v4.1-flash"
# Preserve full autonomous coding allocation (5M/day, 2M/5h rolling).
DEFAULT_AUTONOMOUS_CODING_DAILY_ALLOC = 5_000_000
DEFAULT_AUTONOMOUS_CODING_5H_ALLOC = 2_000_000


def normalize_prompt(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def exact_prompt_hash(prompt: str) -> str:
    return hashlib.sha256(normalize_prompt(prompt).encode("utf-8")).hexdigest()


def structural_prompt_hash(prompt: str) -> str:
    """Hash prompt skeleton with numeric literals and list literals normalized."""
    norm = normalize_prompt(prompt)
    skel = re.sub(r"-?\d+(?:\.\d+)?", "<NUM>", norm)
    skel = re.sub(r"\[[^\]]{1,120}\]", "<LIST>", skel)
    return hashlib.sha256(skel.encode("utf-8")).hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 0. Training-Loader Compatibility (Schemas 1-20, 21-40, 41-60, 61+)
# ---------------------------------------------------------------------------

_DOMAIN_ALIASES = {
    "maths": "mathematics",
    "olympiad_math": "mathematics",
    "mathematics": "mathematics",
    "coding": "coding",
    "computer science and programming": "coding",
    "research": "scientific_research",
    "scientific research methodology": "scientific_research",
    "scientific_research": "scientific_research",
    "reasoning": "logical_reasoning",
    "analytical and logical reasoning": "logical_reasoning",
    "logical_reasoning": "logical_reasoning",
    "neural_architecture": "neural_architecture",
    "debugging": "debugging",
}


def normalize_frontier_record(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Normalize any batch 1-60+ record into a unified training-loader schema."""
    prompt = str(raw.get("prompt") or raw.get("problem") or "").strip()
    response = str(raw.get("response") or raw.get("solution") or "").strip()
    answer = raw.get("answer")
    if answer is None:
        answer = raw.get("final_answer")
    raw_domain = str(raw.get("domain") or "").strip().lower()
    domain = _DOMAIN_ALIASES.get(raw_domain, raw_domain or "unknown")
    task = str(raw.get("task") or raw.get("topic") or raw.get("template") or domain)
    verif = raw.get("verification")
    if isinstance(verif, dict):
        verifier_name = str(raw.get("verifier") or verif.get("method") or "executable")
        verified = verif.get("status", "PASS") == "PASS" or bool(verif.get("code"))
    elif raw.get("verifier"):
        verifier_name = str(raw.get("verifier"))
        verified = bool(raw.get("verified", True))
    else:
        verifier_name = "legacy_bool"
        verified = bool(raw.get("verified", False))
    training_text = f"{prompt}\n{response}" if response else prompt
    return {
        "id": str(raw.get("id") or exact_prompt_hash(prompt)[:12]),
        "domain": domain,
        "raw_domain": str(raw.get("domain") or ""),
        "task": task,
        "difficulty": str(raw.get("difficulty") or (raw.get("meta") or {}).get("difficulty") or "advanced"),
        "prompt": prompt,
        "response": response,
        "answer": answer,
        "verified": verified,
        "verifier": verifier_name,
        "training_text": training_text,
    }


def load_frontier_examples(
    frontier_dir: Path,
    *,
    max_examples: Optional[int] = None,
    domains: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    """Load and normalize examples from batch_*.jsonl across all historical schemas."""
    batch_files = sorted(
        frontier_dir.glob("batch_*.jsonl"),
        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0,
    )
    allowed = {d.lower() for d in domains} if domains else None
    out: List[Dict[str, Any]] = []
    for bf in batch_files:
        for line in bf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                raw = json.loads(line)
            except json.JSONDecodeError:
                continue
            norm = normalize_frontier_record(raw)
            if allowed and norm["domain"] not in allowed:
                continue
            out.append(norm)
            if max_examples is not None and len(out) >= max_examples:
                return out
    return out


# ---------------------------------------------------------------------------
# 1. Dataset Audit
# ---------------------------------------------------------------------------

def audit_frontier_directory(frontier_dir: Path) -> Dict[str, Any]:
    """Audit all batch_*.jsonl files across schemas (1-20, 21-40, 41-60, 61+)."""
    batch_files = sorted(
        frontier_dir.glob("batch_*.jsonl"),
        key=lambda p: int(re.search(r"(\d+)", p.stem).group(1)) if re.search(r"(\d+)", p.stem) else 0,
    )
    total = 0
    domains: Counter = Counter()
    normalized_domains: Counter = Counter()
    tasks: Counter = Counter()
    verifiers: Counter = Counter()
    exact_seen: set[str] = set()
    struct_seen: set[str] = set()
    exact_dups = 0
    struct_dups = 0
    short_solutions = 0
    empty_answers = 0
    missing_provenance = 0
    invalid_json = 0
    per_batch: List[Dict[str, Any]] = []

    for bf in batch_files:
        b_count = 0
        b_exact_dups = 0
        b_short = 0
        for line in bf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                invalid_json += 1
                continue
            norm = normalize_frontier_record(obj)
            total += 1
            b_count += 1
            domains[norm["raw_domain"] or "<missing>"] += 1
            normalized_domains[norm["domain"]] += 1
            tasks[norm["task"]] += 1
            verifiers[norm["verifier"]] += 1
            if "provenance" not in obj:
                missing_provenance += 1
            if len(norm["response"]) < MIN_SOLUTION_CHARS:
                short_solutions += 1
                b_short += 1
            ans = norm["answer"]
            if ans is None or str(ans).strip() == "":
                empty_answers += 1
            eh = exact_prompt_hash(norm["prompt"])
            if eh in exact_seen:
                exact_dups += 1
                b_exact_dups += 1
            exact_seen.add(eh)
            sh = structural_prompt_hash(norm["prompt"])
            if sh in struct_seen:
                struct_dups += 1
            struct_seen.add(sh)
        per_batch.append(
            {
                "file": bf.name,
                "count": b_count,
                "sha256": sha256_file(bf),
                "exact_dups": b_exact_dups,
                "short_solutions": b_short,
            }
        )

    missing_domains = [d for d in FRONTIER_DOMAINS if normalized_domains.get(d, 0) == 0]
    return {
        "batch_count": len(batch_files),
        "total_examples": total,
        "unique_exact_prompts": len(exact_seen),
        "exact_duplicates": exact_dups,
        "unique_structural_templates": len(struct_seen),
        "structural_duplicates": struct_dups,
        "short_solutions": short_solutions,
        "empty_answers": empty_answers,
        "missing_provenance": missing_provenance,
        "invalid_json": invalid_json,
        "domains": dict(domains.most_common()),
        "normalized_domains": dict(normalized_domains.most_common()),
        "missing_frontier_domains": missing_domains,
        "top_tasks": dict(tasks.most_common(15)),
        "verifiers": dict(verifiers),
        "batches": per_batch,
    }


# ---------------------------------------------------------------------------
# 2. Secure Sandboxed Executable Verification (No -I reliance)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    reason: str
    method: str
    computed_answer: Any = None
    diagnostics: str = ""


_ALLOWED_IMPORTS = frozenset(
    {
        "bisect",
        "cmath",
        "collections",
        "dataclasses",
        "decimal",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "operator",
        "random",
        "re",
        "statistics",
        "typing",
    }
)

_FORBIDDEN_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "setattr",
        "vars",
        "os",
        "sys",
        "subprocess",
        "socket",
        "urllib",
        "requests",
        "http",
        "pathlib",
        "shutil",
        "ctypes",
        "multiprocessing",
        "threading",
        "importlib",
    }
)

_FORBIDDEN_ATTRS = frozenset(
    {
        "__builtins__",
        "__class__",
        "__bases__",
        "__subclasses__",
        "__mro__",
        "__globals__",
        "__code__",
        "__closure__",
        "system",
        "popen",
        "environ",
    }
)


def validate_verifier_ast(code: str) -> Optional[str]:
    """Fail-closed AST security check for executable verifier code."""
    try:
        tree = ast.parse(code, mode="exec")
    except SyntaxError as exc:
        return f"VERIFIER_SYNTAX_ERROR:{exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return f"FORBIDDEN_IMPORT:{alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod not in _ALLOWED_IMPORTS:
                return f"FORBIDDEN_IMPORT:{node.module}"
        elif isinstance(node, ast.Name):
            if node.id in _FORBIDDEN_NAMES:
                return f"FORBIDDEN_SYMBOL:{node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in _FORBIDDEN_ATTRS:
                return f"FORBIDDEN_ATTR:{node.attr}"
    return None


def _run_sandboxed_python(code: str, timeout_seconds: float = 5.0) -> Tuple[bool, str, str]:
    """Execute verifier code in an isolated temp dir with AST gate, empty env, stripped builtins, and rlimits."""
    ast_err = validate_verifier_ast(code)
    if ast_err is not None:
        return False, "", ast_err

    # In-subprocess runtime lockdown: restrict __import__ and strip file/exec builtins.
    harness = (
        "import builtins, json, math, itertools, fractions, collections, heapq, bisect\n"
        f"_ALLOWED = {sorted(_ALLOWED_IMPORTS)!r}\n"
        "_orig_import = builtins.__import__\n"
        "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
        "    if level != 0 or name.split('.')[0] not in _ALLOWED:\n"
        "        raise ImportError(f'Blocked import: {name}')\n"
        "    return _orig_import(name, globals, locals, fromlist, level)\n"
        "_safe_builtins = {\n"
        "    k: getattr(builtins, k) for k in (\n"
        "        'abs','all','any','bin','bool','bytes','callable','chr','complex','dict',\n"
        "        'divmod','enumerate','filter','float','format','frozenset','hash','hex',\n"
        "        'int','isinstance','issubclass','iter','len','list','map','max','min',\n"
        "        'next','oct','ord','pow','print','range','repr','reversed','round',\n"
        "        'set','slice','sorted','str','sum','tuple','type','zip',\n"
        "        'Exception','AssertionError','ValueError','TypeError','OverflowError',\n"
        "        'ZeroDivisionError','KeyError','IndexError','StopIteration','RuntimeError'\n"
        "    )\n"
        "}\n"
        "_safe_builtins['__import__'] = _safe_import\n"
        "_ns = {'__builtins__': _safe_builtins, 'json': json, 'math': math, 'itertools': itertools,\n"
        "       'fractions': fractions, 'collections': collections, 'heapq': heapq, 'bisect': bisect}\n"
        f"exec({code!r}, _ns, _ns)\n"
    )

    cpu_limit = max(1, int(math.ceil(timeout_seconds)))

    def _set_limits() -> None:
        os.umask(0o077)
        resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        try:
            resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024, 256 * 1024 * 1024))
        except (ValueError, OSError):
            pass

    try:
        with tempfile.TemporaryDirectory(prefix="vincent_verify_") as sandbox_dir:
            _sandbox_started = time.monotonic()
            proc = subprocess.run(
                build_os_sandbox_command([sys.executable, "-S", "-c", harness]),
                cwd=sandbox_dir,
                capture_output=True,
                text=True,
                timeout=timeout_seconds + 1.0,
                env={"PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1", "LC_ALL": "C"},
                preexec_fn=_set_limits,
            )
            if proc.returncode in (-24, -9) or (proc.returncode != 0 and time.monotonic() - _sandbox_started >= timeout_seconds):
                return False, "", "VERIFIER_TIMEOUT"
            return proc.returncode == 0, proc.stdout.strip(), proc.stderr.strip()
    except subprocess.TimeoutExpired:
        return False, "", "VERIFIER_TIMEOUT"
    except Exception as exc:
        return False, "", f"VERIFIER_EXEC_ERROR:{type(exc).__name__}"


def _extract_final_answer(response: str) -> Optional[str]:
    m = re.search(r"Final answer:\s*(.+?)\.?\s*$", response.strip(), flags=re.IGNORECASE | re.MULTILINE)
    if m:
        return m.group(1).strip()
    return None


def _answers_match(expected: Any, actual: Any) -> bool:
    if expected == actual:
        return True
    try:
        if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
            return abs(float(expected) - float(actual)) <= 1e-6 * max(1.0, abs(float(expected)))
    except (TypeError, ValueError):
        pass
    s_exp = json.dumps(expected, sort_keys=True) if isinstance(expected, (list, dict)) else str(expected).strip().strip('"').strip("'")
    s_act = json.dumps(actual, sort_keys=True) if isinstance(actual, (list, dict)) else str(actual).strip().strip('"').strip("'")
    if s_exp == s_act:
        return True
    try:
        return json.loads(s_exp) == json.loads(s_act)
    except Exception:
        return False


_ELEMENTARY_PATTERNS = (
    re.compile(r"^\s*(?:what is|compute)\s+\d+\s*[+\-*/]\s*\d+\s*\??\s*$", re.IGNORECASE),
    re.compile(r"^\s*say\s+hello\b", re.IGNORECASE),
)


def _is_elementary_or_low_depth(prompt: str, response: str) -> Optional[str]:
    for pat in _ELEMENTARY_PATTERNS:
        if pat.match(prompt):
            return "ELEMENTARY_PROMPT"
    if len(prompt) < MIN_PROMPT_CHARS:
        return "PROMPT_TOO_SHORT"
    if len(response) < MIN_SOLUTION_CHARS:
        return "LOW_DEPTH_SOLUTION"
    if len(set(response.lower().split())) < 10:
        return "REPETITIVE_SOLUTION"
    return None


def verify_example(record: Dict[str, Any], *, timeout_seconds: float = 5.0) -> VerificationResult:
    """Independently verify an example using depth/difficulty gates + sandboxed Python validator."""
    if not isinstance(record, dict):
        return VerificationResult(False, "SCHEMA_INVALID", "schema")
    domain = str(record.get("domain") or "").strip()
    prompt = str(record.get("prompt") or "").strip()
    response = str(record.get("response") or record.get("solution") or "").strip()
    answer = record.get("answer")
    verifier_code = str(record.get("verifier_code") or "").strip()

    if domain not in FRONTIER_DOMAINS:
        return VerificationResult(False, f"INVALID_DOMAIN:{domain}", "schema")
    depth_err = _is_elementary_or_low_depth(prompt, response)
    if depth_err is not None:
        return VerificationResult(False, depth_err, "difficulty_gate")
    if answer is None or str(answer).strip() == "":
        return VerificationResult(False, "EMPTY_ANSWER", "schema")
    if not verifier_code:
        return VerificationResult(False, "NO_EXECUTABLE_VERIFIER", "policy")

    if domain == "debugging":
        buggy = str(record.get("buggy_code") or "").strip()
        fixed = str(record.get("fixed_code") or "").strip()
        if not buggy or not fixed or buggy == fixed:
            return VerificationResult(False, "DEBUGGING_MISSING_DIFF", "schema")

    ok, stdout, stderr = _run_sandboxed_python(verifier_code, timeout_seconds=timeout_seconds)
    if not ok:
        if any(tag in stderr for tag in ("FORBIDDEN_", "VERIFIER_TIMEOUT", "VERIFIER_SYNTAX_ERROR")):
            reason = stderr.splitlines()[-1][:200]
        else:
            reason = f"VALIDATOR_FAILED:{stderr.splitlines()[-1][:200] if stderr else 'NONZERO_EXIT'}"
        return VerificationResult(False, reason, "sandboxed_python", diagnostics=stderr[:400])

    computed = None
    if stdout:
        last_line = stdout.splitlines()[-1].strip()
        try:
            computed = json.loads(last_line)
        except Exception:
            computed = last_line
        if not _answers_match(answer, computed):
            return VerificationResult(
                False,
                "ANSWER_MISMATCH",
                "sandboxed_python",
                computed_answer=computed,
                diagnostics=f"expected={answer!r}, computed={computed!r}",
            )

    extracted = _extract_final_answer(response)
    if extracted is None:
        return VerificationResult(False, "MISSING_FINAL_ANSWER_MARKER", "solution_consistency", computed_answer=computed)
    if not _answers_match(answer, extracted):
        return VerificationResult(
            False,
            "SOLUTION_ANSWER_INCONSISTENT",
            "solution_consistency",
            computed_answer=computed,
            diagnostics=f"answer={answer!r}, extracted={extracted!r}",
        )

    return VerificationResult(
        True,
        "PASS",
        "sandboxed_python",
        computed_answer=computed if computed is not None else answer,
    )


def verify_and_repair_example(
    record: Dict[str, Any],
    *,
    repair_fn: Optional[Callable[[Dict[str, Any], VerificationResult], Optional[Dict[str, Any]]]] = None,
    timeout_seconds: float = 5.0,
) -> Tuple[bool, Dict[str, Any], str]:
    """Verify example; attempt bounded deterministic or API repair; reject if invalid."""
    cand = dict(record)
    res = verify_example(cand, timeout_seconds=timeout_seconds)

    if not res.passed and res.reason == "MISSING_FINAL_ANSWER_MARKER":
        ans = cand.get("answer")
        resp = str(cand.get("response") or "").strip()
        if ans is not None and len(resp) >= MIN_SOLUTION_CHARS:
            ans_str = json.dumps(ans) if isinstance(ans, (list, dict)) else str(ans)
            cand["response"] = f"{resp.rstrip('.')}. Final answer: {ans_str}."
            res = verify_example(cand, timeout_seconds=timeout_seconds)

    if not res.passed and res.reason == "ANSWER_MISMATCH" and res.computed_answer is not None:
        extracted = _extract_final_answer(str(cand.get("response") or ""))
        if extracted is not None and _answers_match(res.computed_answer, extracted):
            cand["answer"] = res.computed_answer
            res = verify_example(cand, timeout_seconds=timeout_seconds)

    if not res.passed and repair_fn is not None:
        repaired = repair_fn(cand, res)
        if isinstance(repaired, dict):
            cand = dict(repaired)
            res = verify_example(cand, timeout_seconds=timeout_seconds)

    if not res.passed:
        return False, cand, res.reason

    prompt = str(cand["prompt"]).strip()
    response = str(cand.get("response") or cand.get("solution") or "").strip()
    p_hash = exact_prompt_hash(prompt)
    s_hash = structural_prompt_hash(prompt)
    v_hash = sha256_bytes(str(cand["verifier_code"]).encode("utf-8"))
    normalized = {
        "id": str(cand.get("id") or f"frontier-v2-{p_hash[:12]}"),
        "domain": str(cand["domain"]),
        "task": str(cand.get("task") or cand["domain"]),
        "difficulty": str(cand.get("difficulty") or "frontier"),
        "lang": str(cand.get("lang") or "en"),
        "prompt": prompt,
        "response": response,
        "answer": cand["answer"],
        "verifier": "sandboxed_python",
        "verifier_code": str(cand["verifier_code"]),
        "verification": {
            "status": "PASS",
            "method": res.method,
            "validator_sha256": v_hash,
        },
        "provenance": {
            "source": str((cand.get("provenance") or {}).get("source") or cand.get("source") or "vincent-frontier-v2"),
            "generator_version": "2.1.0",
            "seed": cand.get("seed"),
            "prompt_sha256": p_hash,
            "structural_hash": s_hash,
            "created_at": datetime.now(timezone.utc).isoformat(),
        },
        "meta": {
            "difficulty_calibrated": True,
            "solution_chars": len(response),
        },
    }
    if "buggy_code" in cand:
        normalized["buggy_code"] = cand["buggy_code"]
    if "fixed_code" in cand:
        normalized["fixed_code"] = cand["fixed_code"]
    return True, normalized, "PASS"


# ---------------------------------------------------------------------------
# 3. High-Diversity Frontier Generators (24 structural families across 6 domains)
# ---------------------------------------------------------------------------

def _gen_mathematics(rng: random.Random, idx: int) -> Dict[str, Any]:
    variant = idx % 4
    if variant == 0:
        primes = rng.sample([101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157], 3)
        rems = [rng.randrange(1, p) for p in primes]
        M = primes[0] * primes[1] * primes[2]
        x = 0
        steps = []
        for p, r in zip(primes, rems):
            Mi = M // p
            inv = pow(Mi, -1, p)
            x = (x + r * Mi * inv) % M
            steps.append(f"M_{p}={Mi}, inv={inv}")
        ans = x
        prompt = (
            f"Solve the simultaneous congruence system x == {rems[0]} (mod {primes[0]}), "
            f"x == {rems[1]} (mod {primes[1]}), x == {rems[2]} (mod {primes[2]}) for the unique "
            f"non-negative integer x < {M}. Show the Chinese Remainder Theorem construction."
        )
        response = (
            f"Since moduli {primes} are pairwise coprime with product M={M}, apply CRT: "
            f"{'; '.join(steps)}. Summing r_i * M_i * inv_i mod {M} yields x={ans}. "
            f"Final answer: {ans}."
        )
        verifier_code = (
            f"primes={primes}; rems={rems}; M={M}; ans={ans}\n"
            "assert all(ans % p == r for p, r in zip(primes, rems))\n"
            "assert 0 <= ans < M\n"
            "print(json.dumps(ans))"
        )
        task = "crt_modular_system"
    elif variant == 1:
        a = rng.randint(2, 11)
        b = rng.randint(1, 9)
        n = rng.randint(14, 28)
        mod = rng.choice([1000003, 1000000007])
        s0, s1 = 2, a
        for _ in range(2, n + 1):
            s0, s1 = s1, (a * s1 + b * s0) % mod
        ans = s1
        prompt = (
            f"Let M = [[{a}, {b}], [1, 0]]. Compute trace(M^{n}) modulo {mod} "
            f"using the Cayley-Hamilton recurrence M^2 = {a}M + {b}I."
        )
        response = (
            f"By Cayley-Hamilton, M^2 - {a}M - {b}I = 0, so s_k = trace(M^k) satisfies "
            f"s_k = {a}*s_{{k-1}} + {b}*s_{{k-2}} with s_0=2, s_1={a}. Iterating to k={n} mod {mod} "
            f"gives {ans}. Final answer: {ans}."
        )
        verifier_code = (
            f"a,b,n,mod={a},{b},{n},{mod}\n"
            "def mul(X,Y): return [[(X[0][0]*Y[0][0]+X[0][1]*Y[1][0])%mod,(X[0][0]*Y[0][1]+X[0][1]*Y[1][1])%mod],"
            "[(X[1][0]*Y[0][0]+X[1][1]*Y[1][0])%mod,(X[1][0]*Y[0][1]+X[1][1]*Y[1][1])%mod]]\n"
            "M=[[a,b],[1,0]]; R=[[1,0],[0,1]]\n"
            "for _ in range(n): R=mul(R,M)\n"
            "print(json.dumps((R[0][0]+R[1][1])%mod))"
        )
        task = "cayley_hamilton_trace"
    elif variant == 2:
        d = rng.randint(2, 8)
        N = rng.randint(18, 45)
        total = sum(Fraction(1, k * (k + d)) for k in range(1, N + 1))
        ans = f"{total.numerator}/{total.denominator}"
        prompt = (
            f"Evaluate the exact rational sum S = sum_{{k=1}}^{{{N}}} 1 / (k * (k + {d})) "
            f"in lowest terms p/q using partial fraction decomposition."
        )
        response = (
            f"Decompose 1/(k(k+{d})) = (1/{d})*(1/k - 1/(k+{d})). Terms telescope cleanly, "
            f"leaving (1/{d})*(sum_{{k=1}}^{d} 1/k - sum_{{k={N+1}}}^{{{N+d}}} 1/k) = {ans}. "
            f"Final answer: {ans}."
        )
        verifier_code = (
            f"s = sum(fractions.Fraction(1, k*(k+{d})) for k in range(1, {N}+1))\n"
            "print(json.dumps(f'{s.numerator}/{s.denominator}'))"
        )
        task = "telescoping_rational_series"
    else:
        # Modular polynomial root counting mod p*q
        p, q = rng.sample([11, 13, 17, 19, 23, 29], 2)
        c = rng.randint(1, p * q - 1)
        deg = rng.choice([2, 3])
        roots = [x for x in range(p * q) if (pow(x, deg, p * q) + c) % (p * q) == 0]
        ans = len(roots)
        prompt = (
            f"Count the exact number of solutions x in [0, {p*q - 1}] to the congruence "
            f"x^{deg} + {c} == 0 (mod {p*q}) by factoring the modulus into primes {p} and {q}."
        )
        response = (
            f"Since gcd({p}, {q}) = 1, by CRT the root count modulo {p*q} equals the product "
            f"of root counts modulo {p} and modulo {q}. Evaluating residues gives {ans} total solutions. "
            f"Final answer: {ans}."
        )
        verifier_code = (
            f"m={p*q}; c={c}; deg={deg}\n"
            "cnt = sum(1 for x in range(m) if (pow(x, deg, m) + c) % m == 0)\n"
            "print(json.dumps(cnt))"
        )
        task = "crt_polynomial_roots"

    return {
        "domain": "mathematics",
        "task": task,
        "difficulty": "frontier",
        "prompt": prompt,
        "response": response,
        "answer": ans,
        "verifier_code": verifier_code,
        "seed": idx,
    }


def _gen_coding(rng: random.Random, idx: int) -> Dict[str, Any]:
    variant = idx % 3
    if variant == 0:
        n = rng.randint(6, 8)
        edges = []
        for u in range(n):
            for v in range(u + 1, n):
                if rng.random() < 0.55:
                    edges.append([u, v, rng.randint(1, 25)])
        if not any(u == 0 for u, _, _ in edges):
            edges.append([0, 1, rng.randint(1, 25)])
        if not any(v == n - 1 for _, v, _ in edges):
            edges.append([n - 2, n - 1, rng.randint(1, 25)])
        dp = [-10**9] * n
        dp[0] = 0
        for u in range(n):
            if dp[u] < 0:
                continue
            for eu, ev, w in edges:
                if eu == u and dp[u] + w > dp[ev]:
                    dp[ev] = dp[u] + w
        ans = dp[n - 1]
        prompt = (
            f"Given a weighted DAG on vertices 0..{n-1} with directed edges (u,v,w)={json.dumps(edges)}, "
            f"design an O(V+E) topological DP algorithm to find the maximum-weight path from 0 to {n-1} "
            f"(or -1000000000 if unreachable) and compute its value."
        )
        response = (
            f"Since all edges satisfy u < v, 0..{n-1} is a valid topological order. "
            f"Initialize dp[0]=0 and dp[v]=-inf; relax each outgoing edge (u,v,w) in order: "
            f"dp[v]=max(dp[v], dp[u]+w). Complexity is O(V+E). The resulting dp[{n-1}] is {ans}. "
            f"Final answer: {ans}."
        )
        verifier_code = (
            f"n={n}; edges={edges}\n"
            "adj=collections.defaultdict(list); ind=[0]*n\n"
            "for u,v,w in edges: adj[u].append((v,w)); ind[v]+=1\n"
            "q=collections.deque([i for i in range(n) if ind[i]==0])\n"
            "dp=[-10**9]*n; dp[0]=0\n"
            "while q:\n"
            "  u=q.popleft()\n"
            "  for v,w in adj[u]:\n"
            "    if dp[u]>-10**9: dp[v]=max(dp[v], dp[u]+w)\n"
            "    ind[v]-=1\n"
            "    if ind[v]==0: q.append(v)\n"
            "print(json.dumps(dp[n-1]))"
        )
        task = "dag_longest_path"
    elif variant == 1:
        jobs = sorted(
            [(s, s + rng.randint(2, 9), rng.randint(5, 35)) for s in (rng.randint(0, 22) for _ in range(8))],
            key=lambda x: x[1],
        )
        import bisect
        ends = [j[1] for j in jobs]
        dp = [0] * (len(jobs) + 1)
        for i, (s, e, w) in enumerate(jobs, 1):
            p = bisect.bisect_right(ends, s, 0, i - 1)
            dp[i] = max(dp[i - 1], dp[p] + w)
        ans = dp[len(jobs)]
        prompt = (
            f"Given intervals (start, end, weight)={json.dumps(jobs)}, design an O(N log N) "
            f"weighted interval scheduling DP using binary search on end times to maximize total weight."
        )
        response = (
            f"Sort intervals by end time. For each job i=(s,e,w), binary-search the rightmost job p "
            f"with end <= s, then dp[i]=max(dp[i-1], dp[p]+w). Time O(N log N), space O(N). "
            f"Optimal total weight is {ans}. Final answer: {ans}."
        )
        verifier_code = (
            f"jobs={jobs}\n"
            "best=0\n"
            "for mask in range(1<<len(jobs)):\n"
            "  sel=[jobs[i] for i in range(len(jobs)) if (mask>>i)&1]\n"
            "  if all(sel[k][1]<=sel[k+1][0] for k in range(len(sel)-1)):\n"
            "    best=max(best, sum(x[2] for x in sel))\n"
            "print(json.dumps(best))"
        )
        task = "weighted_interval_scheduling"
    else:
        # Knapsack with exact weight capacity & item values
        cap = rng.randint(18, 30)
        items = [(rng.randint(3, 12), rng.randint(5, 40)) for _ in range(7)]
        dp = [0] * (cap + 1)
        for w, v in items:
            for c in range(cap, w - 1, -1):
                if dp[c - w] + v > dp[c]:
                    dp[c] = dp[c - w] + v
        ans = dp[cap]
        prompt = (
            f"Solve the 0-1 knapsack problem with capacity {cap} and items (weight, value)={json.dumps(items)} "
            f"using 1D reverse-capacity dynamic programming in O(N*W) time and O(W) space."
        )
        response = (
            f"Iterate items (w,v) and update c from {cap} down to w via dp[c]=max(dp[c], dp[c-w]+v) "
            f"so each item is used at most once. The maximum achievable value is {ans}. Final answer: {ans}."
        )
        verifier_code = (
            f"cap={cap}; items={items}\n"
            "best=0\n"
            "for m in range(1<<len(items)):\n"
            "  w=sum(items[i][0] for i in range(len(items)) if (m>>i)&1)\n"
            "  if w<=cap: best=max(best, sum(items[i][1] for i in range(len(items)) if (m>>i)&1))\n"
            "print(json.dumps(best))"
        )
        task = "knapsack_1d_dp"

    return {
        "domain": "coding",
        "task": task,
        "difficulty": "frontier",
        "prompt": prompt,
        "response": response,
        "answer": ans,
        "verifier_code": verifier_code,
        "seed": idx,
    }


def _gen_scientific_research(rng: random.Random, idx: int) -> Dict[str, Any]:
    variant = idx % 3
    if variant == 0:
        k = rng.randint(4, 6)
        xs = [rng.randint(-12, 12) for _ in range(k)]
        vs = [rng.randint(2, 15) for _ in range(k)]
        ws = [Fraction(1, v) for v in vs]
        sw = sum(ws)
        mu = sum(w * x for w, x in zip(ws, xs)) / sw
        q_stat = sum(w * (x - mu) ** 2 for w, x in zip(ws, xs))
        ans = [f"{mu.numerator}/{mu.denominator}", f"{q_stat.numerator}/{q_stat.denominator}"]
        prompt = (
            f"In a multi-center scientific study with effect estimates x={xs} and sampling variances v={vs}, "
            f"derive the exact rational inverse-variance fixed-effect estimate mu and Cochran heterogeneity "
            f"statistic Q = sum(w_i * (x_i - mu)^2)."
        )
        response = (
            f"Weights w_i = 1/v_i minimize estimator variance under independence. "
            f"mu = sum(w_i x_i)/sum(w_i) = {ans[0]}, and Cochran's Q = sum(w_i (x_i - mu)^2) = {ans[1]}. "
            f"Final answer: {json.dumps(ans)}."
        )
        verifier_code = (
            f"xs={xs}; vs={vs}\n"
            "ws=[fractions.Fraction(1,v) for v in vs]; sw=sum(ws)\n"
            "mu=sum(w*x for w,x in zip(ws,xs))/sw\n"
            "q=sum(w*x*x for w,x in zip(ws,xs)) - sw*mu*mu\n"
            "print(json.dumps([f'{mu.numerator}/{mu.denominator}', f'{q.numerator}/{q.denominator}']))"
        )
        task = "inverse_variance_heterogeneity"
    elif variant == 1:
        # Beta-Binomial conjugate Bayesian posterior mean & variance
        alpha0 = rng.randint(2, 8)
        beta0 = rng.randint(2, 8)
        succ = rng.randint(5, 25)
        trials = succ + rng.randint(5, 25)
        a1 = alpha0 + succ
        b1 = beta0 + (trials - succ)
        mean = Fraction(a1, a1 + b1)
        var = Fraction(a1 * b1, (a1 + b1) ** 2 * (a1 + b1 + 1))
        ans = [f"{mean.numerator}/{mean.denominator}", f"{var.numerator}/{var.denominator}"]
        prompt = (
            f"A binomial experiment observes {succ} successes in {trials} independent trials under a "
            f"conjugate Beta({alpha0}, {beta0}) prior. Derive the exact rational posterior [mean, variance]."
        )
        response = (
            f"By Beta-Binomial conjugacy, the posterior is Beta({a1}, {b1}). Its exact mean is "
            f"{a1}/({a1}+{b1})={ans[0]} and variance is {a1}*{b1}/(({a1+b1})^2*{a1+b1+1})={ans[1]}. "
            f"Final answer: {json.dumps(ans)}."
        )
        verifier_code = (
            f"a1,b1={a1},{b1}\n"
            "m=fractions.Fraction(a1, a1+b1)\n"
            "v=fractions.Fraction(a1*b1, (a1+b1)**2 * (a1+b1+1))\n"
            "print(json.dumps([f'{m.numerator}/{m.denominator}', f'{v.numerator}/{v.denominator}']))"
        )
        task = "beta_binomial_conjugate"
    else:
        # Information matrix determinant for 2-factor linear design
        pts = [(1, rng.randint(-4, 4), rng.randint(-4, 4)) for _ in range(5)]
        xtx = [[sum(p[i] * p[j] for p in pts) for j in range(3)] for i in range(3)]
        # 3x3 exact det
        det_val = (
            xtx[0][0] * (xtx[1][1] * xtx[2][2] - xtx[1][2] * xtx[2][1])
            - xtx[0][1] * (xtx[1][0] * xtx[2][2] - xtx[1][2] * xtx[2][0])
            + xtx[0][2] * (xtx[1][0] * xtx[2][1] - xtx[1][1] * xtx[2][0])
        )
        ans = det_val
        prompt = (
            f"For a homoskedastic linear model with design matrix rows (1, x1, x2)={json.dumps([list(p) for p in pts])}, "
            f"compute the exact Fisher information determinant det(X^T X) used in D-optimal design."
        )
        response = (
            f"Form the 3x3 Gram matrix X^T X = {json.dumps(xtx)} and expand its determinant via "
            f"cofactors (equivalently Cauchy-Binet over 3-row subsets), yielding {det_val}. "
            f"Final answer: {ans}."
        )
        verifier_code = (
            f"pts={json.dumps([list(p) for p in pts])}\n"
            "tot=0\n"
            "for a,b,c in itertools.combinations(pts, 3):\n"
            "  d = a[0]*(b[1]*c[2]-b[2]*c[1]) - a[1]*(b[0]*c[2]-b[2]*c[0]) + a[2]*(b[0]*c[1]-b[1]*c[0])\n"
            "  tot += d*d\n"
            "print(json.dumps(tot))"
        )
        task = "d_optimal_cauchy_binet"

    return {
        "domain": "scientific_research",
        "task": task,
        "difficulty": "frontier",
        "prompt": prompt,
        "response": response,
        "answer": ans,
        "verifier_code": verifier_code,
        "seed": idx,
    }


def _gen_neural_architecture(rng: random.Random, idx: int) -> Dict[str, Any]:
    variant = idx % 3
    if variant == 0:
        layers = rng.randint(8, 64)
        n_heads = rng.choice([8, 12, 16, 24, 32])
        head_dim = rng.choice([64, 96, 128])
        d_model = n_heads * head_dim
        kv_heads = rng.choice([h for h in (1, 2, 4, 8) if n_heads % h == 0])
        d_ff = ((int(d_model * 8 // 3) + 63) // 64) * 64 + rng.choice([0, 64, 128])
        kv_bytes_per_tok = 2 * layers * kv_heads * head_dim * 2
        swiglu_params_per_layer = 3 * d_model * d_ff
        ans = [kv_bytes_per_tok, swiglu_params_per_layer]
        prompt = (
            f"A transformer has L={layers} layers, d_model={d_model}, n_heads={n_heads}, "
            f"n_kv_heads={kv_heads} (GQA), and SwiGLU MLP hidden dimension d_ff={d_ff} (no bias). "
            f"Compute [KV_cache_bytes_per_token_bf16, swiglu_params_per_layer]."
        )
        response = (
            f"Head dim is {d_model}/{n_heads}={head_dim}. Each layer stores K and V of shape "
            f"({kv_heads}, {head_dim}) in 2-byte BF16, giving 2*{layers}*{kv_heads}*{head_dim}*2={kv_bytes_per_tok} bytes/token. "
            f"SwiGLU uses gate, up, down projections: 3*{d_model}*{d_ff}={swiglu_params_per_layer} params/layer. "
            f"Final answer: {json.dumps(ans)}."
        )
        verifier_code = (
            f"L,d,nh,nkv,dff={layers},{d_model},{n_heads},{kv_heads},{d_ff}\n"
            "hd=d//nh; kv=2*L*nkv*hd*2; sw=3*d*dff\n"
            "print(json.dumps([kv, sw]))"
        )
        task = "gqa_kv_swiglu_accounting"
    elif variant == 1:
        m = rng.randrange(512, 8193, 64)
        n = rng.randrange(512, 8193, 64)
        adafactor_elems = m + n
        adamw_elems = 2 * m * n
        ratio = round(adamw_elems / adafactor_elems, 2)
        ans = [adafactor_elems, adamw_elems]
        prompt = (
            f"For a linear weight matrix W of shape ({m}, {n}), compare the optimizer state element count "
            f"of factored Adafactor (row + column second-moment factors, no momentum) vs AdamW (m and v). "
            f"Return [adafactor_state_elements, adamw_state_elements]."
        )
        response = (
            f"Factored Adafactor stores row factor of size {m} and column factor of size {n}, totaling "
            f"{adafactor_elems} elements. AdamW stores full m and v tensors of size 2*{m}*{n}={adamw_elems} "
            f"(a {ratio}x reduction). Final answer: {json.dumps(ans)}."
        )
        verifier_code = (
            f"m,n={m},{n}\n"
            "print(json.dumps([m+n, 2*m*n]))"
        )
        task = "adafactor_vs_adamw_memory"
    else:
        # Roofline arithmetic intensity of batched GEMM (B, M, K) @ (K, N) in BF16 (2 bytes)
        B = rng.choice([1, 4, 8, 16, 32])
        M = rng.choice([128, 256, 512, 1024])
        K = rng.choice([512, 1024, 2048])
        N = rng.choice([512, 1024, 2048])
        flops = 2 * B * M * K * N
        bytes_moved = 2 * (B * M * K + K * N + B * M * N)
        intensity = round(flops / bytes_moved, 4)
        ans = intensity
        prompt = (
            f"Compute the roofline arithmetic intensity (FLOPs/byte) of a BF16 (2 bytes/element) batched "
            f"matrix multiply ({B}, {M}, {K}) x ({K}, {N}) assuming one read of inputs and one write of output, "
            f"rounded to 4 decimal places."
        )
        response = (
            f"Total FLOPs = 2*{B}*{M}*{K}*{N} = {flops}. Total bytes moved = 2*({B}*{M}*{K} + {K}*{N} + {B}*{M}*{N}) "
            f"= {bytes_moved}. Arithmetic intensity = {flops}/{bytes_moved} = {intensity} FLOPs/byte. "
            f"Final answer: {ans}."
        )
        verifier_code = (
            f"B,M,K,N={B},{M},{K},{N}\n"
            "flops=2*B*M*K*N; bm=2*(B*M*K + K*N + B*M*N)\n"
            "print(json.dumps(round(flops/bm, 4)))"
        )
        task = "gemm_roofline_intensity"

    return {
        "domain": "neural_architecture",
        "task": task,
        "difficulty": "frontier",
        "prompt": prompt,
        "response": response,
        "answer": ans,
        "verifier_code": verifier_code,
        "seed": idx,
    }


def _gen_debugging(rng: random.Random, idx: int) -> Dict[str, Any]:
    variant = idx % 3
    if variant == 0:
        vals = [rng.randint(800, 1200), rng.randint(801, 1205), rng.randint(795, 1199)]
        m_val = max(vals)
        expected = round(m_val + math.log(sum(math.exp(v - m_val) for v in vals)), 6)
        buggy_code = (
            "import math\n"
            "def logsumexp(xs):\n"
            "    return math.log(sum(math.exp(x) for x in xs))\n"
        )
        fixed_code = (
            "import math\n"
            "def logsumexp(xs):\n"
            "    m = max(xs)\n"
            "    return m + math.log(sum(math.exp(x - m) for x in xs))\n"
        )
        prompt = (
            f"The function below raises OverflowError on large logits {vals}:\n"
            f"```python\n{buggy_code}```\n"
            f"Diagnose the root cause, provide the numerically stable fix, and compute round(logsumexp({vals}), 6)."
        )
        response = (
            f"math.exp(x) overflows IEEE-754 float64 for x > 709.78. Factoring out m=max(xs)={m_val} "
            f"keeps exponents <= 0 so exp(x-m) in (0, 1] never overflows. Evaluating gives {expected}. "
            f"Final answer: {expected}."
        )
        verifier_code = (
            f"{buggy_code}\n"
            "try:\n"
            f"    logsumexp({vals})\n"
            "    raise AssertionError('buggy code should fail')\n"
            "except OverflowError:\n"
            "    pass\n"
            f"{fixed_code}\n"
            f"res = round(logsumexp({vals}), 6)\n"
            "print(json.dumps(res))"
        )
        task = "debug_logsumexp_overflow"
        ans = expected
    elif variant == 1:
        n = rng.randint(4, 9)
        buggy_code = (
            "def build_grid(n, fill=0):\n"
            "    grid = [[fill] * n] * n\n"
            "    for i in range(n):\n"
            "        grid[i][i] = 1\n"
            "    return sum(sum(r) for r in grid)\n"
        )
        fixed_code = (
            "def build_grid(n, fill=0):\n"
            "    grid = [[fill] * n for _ in range(n)]\n"
            "    for i in range(n):\n"
            "        grid[i][i] = 1\n"
            "    return sum(sum(r) for r in grid)\n"
        )
        ans = n
        prompt = (
            f"The function below returns {n*n} instead of {n} when called as build_grid({n}):\n"
            f"```python\n{buggy_code}```\n"
            f"Identify the aliasing bug, write the fixed function, and state the corrected return value."
        )
        response = (
            f"`[[fill] * n] * n` replicates references to the exact same row list {n} times, so writing "
            f"grid[i][i]=1 mutates every row simultaneously. Using a list comprehension `[[fill]*n for _ in range(n)]` "
            f"allocates distinct rows, yielding diagonal sum {n}. Final answer: {ans}."
        )
        verifier_code = (
            f"{buggy_code}\n"
            f"assert build_grid({n}) != {n}\n"
            f"{fixed_code}\n"
            f"res = build_grid({n})\n"
            "print(json.dumps(res))"
        )
        task = "debug_row_aliasing"
    else:
        # Gradient accumulation scaling bug: dividing loss only by micro_batch instead of total_accum_steps
        accum = rng.randint(3, 8)
        grads = [rng.randint(2, 10) for _ in range(accum)]
        buggy_code = (
            "def accum_grad(grads):\n"
            "    acc = 0.0\n"
            "    for g in grads:\n"
            "        acc += g\n"
            "    return acc\n"
        )
        fixed_code = (
            "def accum_grad(grads):\n"
            "    acc = 0.0\n"
            "    for g in grads:\n"
            "        acc += g / len(grads)\n"
            "    return round(acc, 6)\n"
        )
        ans = round(sum(g / accum for g in grads), 6)
        prompt = (
            f"The gradient accumulation helper below inflates effective learning rate by {accum}x on micro-batch "
            f"gradients {grads}:\n```python\n{buggy_code}```\n"
            f"Explain the scaling bug, fix it to average across accumulation steps, and return round(accum_grad({grads}), 6)."
        )
        response = (
            f"Summing micro-batch gradients without dividing by accumulation steps {accum} scales the update "
            f"by {accum}x. Dividing each micro-batch gradient by len(grads)={accum} restores exact batch-mean "
            f"equivalence, giving {ans}. Final answer: {ans}."
        )
        verifier_code = (
            f"{buggy_code}\n"
            f"assert accum_grad({grads}) != {ans}\n"
            f"{fixed_code}\n"
            f"print(json.dumps(accum_grad({grads})))"
        )
        task = "debug_grad_accum_scaling"

    return {
        "domain": "debugging",
        "task": task,
        "difficulty": "frontier",
        "prompt": prompt,
        "response": response,
        "answer": ans,
        "buggy_code": buggy_code,
        "fixed_code": fixed_code,
        "verifier_code": verifier_code,
        "seed": idx,
    }


def _gen_logical_reasoning(rng: random.Random, idx: int) -> Dict[str, Any]:
    variant = idx % 2
    if variant == 0:
        n_vars = 5
        clauses = []
        for _ in range(rng.randint(6, 9)):
            vs = rng.sample(range(n_vars), 3)
            clauses.append([(v, rng.choice([True, False])) for v in vs])
        sat_count = 0
        for mask in range(1 << n_vars):
            if all(any(((mask >> v) & 1) == int(pos) for v, pos in cl) for cl in clauses):
                sat_count += 1
        ans = sat_count
        prompt = (
            f"Consider a 3-SAT formula over Boolean variables x0..x{n_vars-1} with clauses "
            f"{json.dumps(clauses)} where [v, true] means x_v and [v, false] means NOT x_v. "
            f"Count the exact number of satisfying assignments out of {1 << n_vars}."
        )
        response = (
            f"Evaluate each of the {1 << n_vars} assignments against all {len(clauses)} 3-literal clauses; "
            f"an assignment satisfies the formula iff every clause has at least one true literal. "
            f"Exact model count is {sat_count}. Final answer: {sat_count}."
        )
        verifier_code = (
            f"n={n_vars}; clauses={clauses}\n"
            "cnt=sum(1 for m in range(1<<n) if all(any(((m>>v)&1)==int(p) for v,p in cl) for cl in clauses))\n"
            "print(json.dumps(cnt))"
        )
        task = "exact_3sat_model_count"
    else:
        # Backward-induction minimax value on a 2-ply zero-sum game tree
        leaves = [rng.randint(-15, 25) for _ in range(8)]
        # Max at root (2 choices) -> Min (2 choices) -> Max (2 leaves)
        max_lvl = [max(leaves[i], leaves[i + 1]) for i in range(0, 8, 2)]
        min_lvl = [min(max_lvl[0], max_lvl[1]), min(max_lvl[2], max_lvl[3])]
        ans = max(min_lvl)
        prompt = (
            f"In a 3-ply alternating zero-sum game (MAX -> MIN -> MAX) with leaf payoffs {leaves} "
            f"(left to right, branching factor 2 at every node), compute the exact minimax value under optimal play."
        )
        response = (
            f"At ply 3 (MAX), node values are {max_lvl}. At ply 2 (MIN), minimizing pairs gives {min_lvl}. "
            f"At the root (MAX), choosing the larger branch yields {ans}. Final answer: {ans}."
        )
        verifier_code = (
            f"L={leaves}\n"
            "m1=[max(L[i],L[i+1]) for i in range(0,8,2)]\n"
            "m2=[min(m1[0],m1[1]), min(m1[2],m1[3])]\n"
            "print(json.dumps(max(m2)))"
        )
        task = "minimax_game_tree"

    return {
        "domain": "logical_reasoning",
        "task": task,
        "difficulty": "frontier",
        "prompt": prompt,
        "response": response,
        "answer": ans,
        "verifier_code": verifier_code,
        "seed": idx,
    }


LOCAL_GENERATORS: Dict[str, Callable[[random.Random, int], Dict[str, Any]]] = {
    "mathematics": _gen_mathematics,
    "coding": _gen_coding,
    "scientific_research": _gen_scientific_research,
    "neural_architecture": _gen_neural_architecture,
    "debugging": _gen_debugging,
    "logical_reasoning": _gen_logical_reasoning,
}


# ---------------------------------------------------------------------------
# 4. Inferaft DeepSeek V4.1 Flash Generator (Confirmed Surplus Only)
# ---------------------------------------------------------------------------

def _default_inferaft_transport(url: str, payload: Dict[str, Any], api_key: str, timeout: float) -> Dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def check_confirmed_surplus(
    quota_ledger: DailyTokenLedger,
    *,
    estimated_tokens: int,
    autonomous_coding_daily_alloc: int = DEFAULT_AUTONOMOUS_CODING_DAILY_ALLOC,
    autonomous_coding_5h_alloc: int = DEFAULT_AUTONOMOUS_CODING_5H_ALLOC,
    require_provider_telemetry: bool = True,
) -> Tuple[bool, str, Dict[str, Any]]:
    """Verify independently confirmed surplus capacity above autonomous coding's full allocation."""
    snap = quota_ledger.snapshot()
    if snap.get("billing_blocked"):
        return False, "skipped_billing_blocked", snap

    basis = str(snap.get("quota_basis") or "LOCAL_ACCOUNTING")
    if require_provider_telemetry and basis != "PROVIDER_TELEMETRY":
        return False, "skipped_unconfirmed_surplus", snap

    safe_rem = int(snap.get("safe_remaining_tokens", 0))
    rolling_cap = int(snap.get("rolling_5h_cap", 2_000_000))
    rolling_used = int(snap.get("rolling_5h_used_tokens", 0))
    rolling_rem = max(0, rolling_cap - rolling_used)
    daily_allowance = int(snap.get("daily_allowance", 5_000_000))
    total_used = int(snap.get("vincent_used_tokens", 0)) + int(snap.get("external_used_tokens", 0))
    daily_rem = max(0, daily_allowance - total_used)

    # Preserve autonomous coding's full 5M/day and 2M/5h allocation:
    # dataset generation may only consume confirmed capacity strictly above those allocations.
    surplus_daily = max(0, daily_rem - autonomous_coding_daily_alloc)
    surplus_5h = max(0, rolling_rem - autonomous_coding_5h_alloc)
    confirmed_surplus = min(safe_rem, surplus_daily, surplus_5h)

    if confirmed_surplus < estimated_tokens:
        return False, "skipped_quota_reserve", {**snap, "confirmed_surplus_tokens": confirmed_surplus}
    return True, "OK", {**snap, "confirmed_surplus_tokens": confirmed_surplus}


def generate_deepseek_frontier_examples(
    *,
    domain: str,
    count: int = 8,
    api_key: Optional[str] = None,
    quota_ledger: Optional[DailyTokenLedger] = None,
    autonomous_coding_daily_alloc: int = DEFAULT_AUTONOMOUS_CODING_DAILY_ALLOC,
    autonomous_coding_5h_alloc: int = DEFAULT_AUTONOMOUS_CODING_5H_ALLOC,
    require_provider_telemetry: bool = True,
    run_id: str = "frontier-dataset",
    transport: Optional[Callable[[str, Dict[str, Any], str, float], Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Generate frontier examples via Inferaft DeepSeek V4.1 Flash using only confirmed surplus."""
    key = api_key if api_key is not None else os.environ.get("INFERAFT_API_KEY", "")
    if not key:
        return [], {"status": "skipped_no_api_key", "tokens_used": 0}

    est_tokens = min(16384, max(2048, count * 900))
    reservation = None
    if quota_ledger is not None:
        ok_surplus, skip_reason, snap = check_confirmed_surplus(
            quota_ledger,
            estimated_tokens=est_tokens,
            autonomous_coding_daily_alloc=autonomous_coding_daily_alloc,
            autonomous_coding_5h_alloc=autonomous_coding_5h_alloc,
            require_provider_telemetry=require_provider_telemetry,
        )
        if not ok_surplus:
            return [], {
                "status": skip_reason,
                "tokens_used": 0,
                "quota_basis": snap.get("quota_basis"),
                "confirmed_surplus_tokens": snap.get("confirmed_surplus_tokens", 0),
            }
        reservation = quota_ledger.reserve(est_tokens, run_id=run_id, task_id=f"frontier-{domain}")

    system = (
        "Generate genuinely advanced frontier examples as JSON: "
        '{"examples":[{"domain":"' + domain + '","task":"short_id","prompt":"...",'
        '"response":"step-by-step derivation ... Final answer: <val>.","answer":<val>,'
        '"verifier_code":"python script ending with print(json.dumps(computed_answer))"}]}. '
        "Every example MUST include executable Python verifier_code using only math/fractions/itertools/collections/json "
        "that independently computes and prints JSON-encoded answer. Never rely on agreement alone."
    )
    payload = {
        "model": DEEPSEEK_MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": f"Generate {count} diverse, hard {domain} examples."},
        ],
        "temperature": 0.4,
        "max_tokens": min(16384, max(2048, count * 800)),
        "response_format": {"type": "json_object"},
    }
    try:
        res = (transport or _default_inferaft_transport)(
            f"{INFERAFT_BASE_URL}/chat/completions", payload, key, 180.0
        )
    except Exception as exc:
        if quota_ledger is not None and reservation is not None:
            code = getattr(exc, "code", None)
            quota_ledger.reconcile(
                reservation,
                failed_before_send=(code in (400, 401, 403, 429)),
                uncertain_consumption=(code not in (400, 401, 403, 429)),
                billing_blocked=(code == 402),
            )
        return [], {"status": "error", "error": f"{type(exc).__name__}: {str(exc)[:200]}", "tokens_used": 0}

    usage = res.get("usage") or {}
    p_tok = int(usage.get("prompt_tokens") or 0)
    c_tok = int(usage.get("completion_tokens") or 0)
    if quota_ledger is not None and reservation is not None:
        quota_ledger.reconcile(reservation, prompt_tokens=p_tok, completion_tokens=c_tok)

    try:
        content = res["choices"][0]["message"]["content"]
        raw = json.loads(content)
        examples = [e for e in (raw.get("examples") or []) if isinstance(e, dict)]
        for e in examples:
            e.setdefault("domain", domain)
            e.setdefault("source", "inferaft:deepseek-v4.1-flash")
        return examples, {
            "status": "ok",
            "tokens_used": p_tok + c_tok,
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "generated": len(examples),
        }
    except Exception as exc:
        return [], {"status": "parse_error", "error": f"{type(exc).__name__}: {str(exc)[:200]}", "tokens_used": p_tok + c_tok}


# ---------------------------------------------------------------------------
# 5. Locked, Resumable 10M-Scale SQLite Dedupe + No-Overwrite 500-Batch Writer
# ---------------------------------------------------------------------------

class DedupeIndex:
    """SQLite-backed exact & structural prompt deduplication index (scales to 10M+)."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS seen_prompts ("
            "exact_hash TEXT PRIMARY KEY, "
            "structural_hash TEXT NOT NULL, "
            "batch_num INTEGER NOT NULL)"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_struct ON seen_prompts(structural_hash)"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def check(self, prompt: str, *, allow_structural_reuse_limit: int = DEFAULT_STRUCTURAL_REUSE_LIMIT) -> Optional[str]:
        eh = exact_prompt_hash(prompt)
        row = self._conn.execute("SELECT 1 FROM seen_prompts WHERE exact_hash=?", (eh,)).fetchone()
        if row is not None:
            return "EXACT_DUPLICATE"
        sh = structural_prompt_hash(prompt)
        cnt = self._conn.execute(
            "SELECT COUNT(*) FROM seen_prompts WHERE structural_hash=?", (sh,)
        ).fetchone()[0]
        if cnt >= allow_structural_reuse_limit:
            return "STRUCTURAL_DUPLICATE"
        return None

    def add(self, prompt: str, batch_num: int) -> None:
        eh = exact_prompt_hash(prompt)
        sh = structural_prompt_hash(prompt)
        self._conn.execute(
            "INSERT OR IGNORE INTO seen_prompts(exact_hash, structural_hash, batch_num) VALUES (?, ?, ?)",
            (eh, sh, int(batch_num)),
        )
        self._conn.commit()

    def seed_from_jsonl_dir(self, frontier_dir: Path) -> int:
        added = 0
        for bf in sorted(frontier_dir.glob("batch_*.jsonl")):
            m = re.search(r"(\d+)", bf.stem)
            bnum = int(m.group(1)) if m else 0
            rows = []
            for line in bf.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    raw = json.loads(line)
                    p = str(raw.get("prompt") or raw.get("problem") or "")
                except json.JSONDecodeError:
                    continue
                if p:
                    rows.append((exact_prompt_hash(p), structural_prompt_hash(p), bnum))
            if rows:
                self._conn.executemany(
                    "INSERT OR IGNORE INTO seen_prompts(exact_hash, structural_hash, batch_num) VALUES (?, ?, ?)",
                    rows,
                )
                self._conn.commit()
                added += len(rows)
        return added


class FrontierDatasetPipeline:
    """Locked, resumable pipeline producing verified 500-example JSONL batches from batch 61+."""

    def __init__(
        self,
        out_dir: Path,
        *,
        start_batch: int = DEFAULT_START_BATCH,
        batch_size: int = BATCH_SIZE,
        target_total: int = TARGET_TOTAL_EXAMPLES,
        allow_structural_reuse_limit: int = DEFAULT_STRUCTURAL_REUSE_LIMIT,
    ):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.out_dir / ".frontier_pipeline.lock"
        self.batch_size = int(batch_size)
        self.target_total = int(target_total)
        self.allow_structural_reuse_limit = int(allow_structural_reuse_limit)
        self.state_path = self.out_dir / "frontier_state.json"
        self.manifest_path = self.out_dir / "verification_manifest.json"
        self.dedupe = DedupeIndex(self.out_dir / "dedupe_index.sqlite")
        with self._locked():
            self.state = self._load_or_init_state(max(DEFAULT_START_BATCH, int(start_batch)) if start_batch == DEFAULT_START_BATCH else int(start_batch))

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+", encoding="ascii") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def close(self) -> None:
        self.dedupe.close()

    def _highest_existing_batch(self) -> int:
        highest = 0
        for bf in self.out_dir.glob("batch_*.jsonl"):
            m = re.fullmatch(r"batch_(\d+)\.jsonl", bf.name)
            if m:
                highest = max(highest, int(m.group(1)))
        return highest

    def _load_or_init_state(self, start_batch: int) -> Dict[str, Any]:
        highest = self._highest_existing_batch()
        safe_start = max(int(start_batch), highest + 1)
        if self.state_path.exists():
            st = json.loads(self.state_path.read_text(encoding="utf-8"))
            if int(st.get("next_batch_number", 0)) <= highest:
                st["next_batch_number"] = highest + 1
                self._save_state(st)
            return st
        state = {
            "schema": "vincent-frontier-pipeline-v2",
            "next_batch_number": safe_start,
            "total_accepted": 0,
            "total_rejected": 0,
            "rejection_counts": {},
            "target_total": self.target_total,
            "cursor": 0,
            "committed_batch_sha256s": [],
        }
        self._save_state(state)
        return state

    def _save_state(self, state: Optional[Dict[str, Any]] = None) -> None:
        data = state or self.state
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.state_path)

    def _partial_path(self, batch_num: int) -> Path:
        return self.out_dir / f"batch_{batch_num}.partial.jsonl"

    def _final_path(self, batch_num: int) -> Path:
        return self.out_dir / f"batch_{batch_num}.jsonl"

    def _update_manifest(self, batch_file: Path, records: Sequence[Dict[str, Any]]) -> str:
        manifest: Dict[str, Any] = {"total": 0, "batches": [], "domains": {}}
        if self.manifest_path.exists():
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        dom_counts = Counter(manifest.get("domains") or {})
        for r in records:
            dom_counts[r["domain"]] += 1
        manifest["domains"] = dict(dom_counts)
        manifest["total"] = int(manifest.get("total", 0)) + len(records)
        batch_sha = sha256_file(batch_file)
        batches = [b for b in (manifest.get("batches") or []) if b.get("file") != batch_file.name]
        batches.append(
            {
                "file": batch_file.name,
                "count": len(records),
                "sha256": batch_sha,
                "verifier": "sandboxed_python",
                "created_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        manifest["batches"] = batches
        tmp = self.manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(tmp, self.manifest_path)
        return batch_sha

    def ingest_candidates(
        self,
        candidates: Iterable[Dict[str, Any]],
        *,
        repair_fn: Optional[Callable[[Dict[str, Any], VerificationResult], Optional[Dict[str, Any]]]] = None,
    ) -> Dict[str, Any]:
        """Verify, deduplicate, and stage candidates into locked 500-example JSONL batches."""
        with self._locked():
            self.state = self._load_or_init_state(self.state["next_batch_number"])
            accepted_now = 0
            rejected_now = 0
            batches_finalized: List[str] = []

            bnum = int(self.state["next_batch_number"])
            while self._final_path(bnum).exists():
                bnum += 1
                self.state["next_batch_number"] = bnum

            ppath = self._partial_path(bnum)
            buffered: List[Dict[str, Any]] = []
            if ppath.exists():
                for line in ppath.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        buffered.append(json.loads(line))

            for raw in candidates:
                if self.state["total_accepted"] >= self.target_total:
                    break
                dup_reason = self.dedupe.check(
                    str(raw.get("prompt") or raw.get("problem") or ""),
                    allow_structural_reuse_limit=self.allow_structural_reuse_limit,
                )
                if dup_reason is not None:
                    rejected_now += 1
                    self.state["total_rejected"] += 1
                    rc = self.state["rejection_counts"]
                    rc[dup_reason] = int(rc.get(dup_reason, 0)) + 1
                    continue

                ok, rec, status = verify_and_repair_example(raw, repair_fn=repair_fn)
                if not ok:
                    rejected_now += 1
                    self.state["total_rejected"] += 1
                    rc = self.state["rejection_counts"]
                    rc[status] = int(rc.get(status, 0)) + 1
                    continue

                self.dedupe.add(rec["prompt"], bnum)
                buffered.append(rec)
                with ppath.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec, ensure_ascii=True) + "\n")
                accepted_now += 1
                self.state["total_accepted"] += 1
                self.state["cursor"] += 1

                if len(buffered) >= self.batch_size:
                    while self._final_path(bnum).exists():
                        bnum += 1
                    final_path = self._final_path(bnum)
                    payload_text = "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in buffered[: self.batch_size])
                    payload_sha = sha256_bytes(payload_text.encode("utf-8"))
                    committed_shas = set(self.state.get("committed_batch_sha256s") or [])
                    if payload_sha not in committed_shas:
                        tmp_final = final_path.with_suffix(".tmp")
                        tmp_final.write_text(payload_text, encoding="utf-8")
                        os.replace(tmp_final, final_path)
                        self._update_manifest(final_path, buffered[: self.batch_size])
                        committed_shas.add(payload_sha)
                        self.state["committed_batch_sha256s"] = sorted(committed_shas)
                        batches_finalized.append(final_path.name)

                    leftover = buffered[self.batch_size :]
                    if leftover:
                        ppath.write_text(
                            "".join(json.dumps(r, ensure_ascii=True) + "\n" for r in leftover),
                            encoding="utf-8",
                        )
                    elif ppath.exists():
                        ppath.unlink()
                    bnum += 1
                    self.state["next_batch_number"] = bnum
                    ppath = self._partial_path(bnum)
                    buffered = leftover

                self._save_state()

            self._save_state()
            return {
                "accepted": accepted_now,
                "rejected": rejected_now,
                "batches_finalized": batches_finalized,
                "next_batch_number": self.state["next_batch_number"],
                "total_accepted": self.state["total_accepted"],
                "total_rejected": self.state["total_rejected"],
                "partial_count": len(buffered),
            }

    def generate_local_batch(self, count: int, *, seed: int = 20261228) -> Dict[str, Any]:
        """Generate `count` diverse, independently verified examples using local generators."""
        domains = list(FRONTIER_DOMAINS)
        total_acc = 0
        total_rej = 0
        finalized: List[str] = []
        partial_cnt = 0
        attempt_idx = int(self.state["cursor"])
        rng = random.Random(seed + attempt_idx)
        max_attempts = max(count * 3, count + 20)
        attempts = 0
        while total_acc < count and attempts < max_attempts and self.state["total_accepted"] < self.target_total:
            need = min(count - total_acc, max_attempts - attempts)
            batch_cands = []
            for _ in range(need):
                dom = domains[attempt_idx % len(domains)]
                batch_cands.append(LOCAL_GENERATORS[dom](rng, attempt_idx // len(domains)))
                attempt_idx += 1
                attempts += 1
            res = self.ingest_candidates(batch_cands)
            total_acc += res["accepted"]
            total_rej += res["rejected"]
            finalized.extend(res["batches_finalized"])
            partial_cnt = res["partial_count"]
        return {
            "accepted": total_acc,
            "rejected": total_rej,
            "batches_finalized": finalized,
            "next_batch_number": self.state["next_batch_number"],
            "total_accepted": self.state["total_accepted"],
            "total_rejected": self.state["total_rejected"],
            "partial_count": partial_cnt,
        }
