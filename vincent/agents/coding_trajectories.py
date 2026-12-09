"""Autonomous coding intelligence utilities: multi-file dependency reasoning, anti-false-verification receipts,
regression-safe workspace rollback, and reusable execution-verified coding trajectories.

Works alongside `vincent.agents.workspace`, `vincent.agents.package_checks`, and `vincent.code_checks` without
weakening sandbox confinement or claiming verification when sandbox execution is skipped or fails.
"""
from __future__ import annotations

import ast
import difflib
import hashlib
import json
from collections import deque
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from .package_checks import load_test_suite, run_hidden_tests


# ------------------------------------------------------------------ 1. Repository-level multi-file dependency graph
def _module_name(rel_path: str, package_roots: Sequence[str] = ("src",)) -> str:
    p = rel_path.replace("\\", "/")
    for root in package_roots:
        prefix = root.strip("/") + "/"
        if prefix != "/" and p.startswith(prefix):
            p = p[len(prefix):]
            break
    if p.endswith("/__init__.py"):
        p = p[:-len("/__init__.py")]
    elif p.endswith(".py"):
        p = p[:-3]
    return p.replace("/", ".")


def _resolve_relative(current_mod: str, is_pkg_init: bool, level: int, target: Optional[str]) -> str:
    parts = current_mod.split(".") if current_mod else []
    base = parts if is_pkg_init else parts[:-1]
    up = max(0, level - 1)
    prefix = base[:len(base) - up] if up <= len(base) else []
    if target:
        prefix = prefix + target.split(".")
    return ".".join(p for p in prefix if p)


def build_dependency_graph(files: Mapping[str, str], package_roots: Sequence[str] = ("src",)) -> Dict[str, Any]:
    """Parse Python AST imports across `files` ({rel_path: source}) and return forward/reverse dependency maps and cycles."""
    path_by_mod: Dict[str, str] = {}
    mod_by_path: Dict[str, str] = {}
    for rel in sorted(files):
        if rel.endswith(".py"):
            mod = _module_name(rel, package_roots)
            mod_by_path[rel] = mod
            path_by_mod[mod] = rel

    deps: Dict[str, Set[str]] = {rel: set() for rel in mod_by_path}
    rdeps: Dict[str, Set[str]] = {rel: set() for rel in mod_by_path}
    parse_errors: Dict[str, str] = {}

    def _match_module(name: str) -> Optional[str]:
        parts = name.split(".")
        for k in range(len(parts), 0, -1):
            cand = ".".join(parts[:k])
            if cand in path_by_mod:
                return path_by_mod[cand]
        return None

    for rel, mod in mod_by_path.items():
        try:
            tree = ast.parse(files[rel])
        except SyntaxError as exc:
            parse_errors[rel] = f"SyntaxError:{exc.lineno}"
            continue
        is_init = rel.replace("\\", "/").endswith("/__init__.py") or rel == "__init__.py"
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    tgt = _match_module(alias.name)
                    if tgt and tgt != rel:
                        deps[rel].add(tgt)
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    full = _resolve_relative(mod, is_init, node.level, node.module)
                else:
                    full = node.module or ""
                tgt = _match_module(full) if full else None
                if tgt and tgt != rel:
                    deps[rel].add(tgt)
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    sub = f"{full}.{alias.name}" if full else alias.name
                    stgt = _match_module(sub)
                    if stgt and stgt != rel:
                        deps[rel].add(stgt)

    for src, targets in deps.items():
        for tgt in targets:
            rdeps[tgt].add(src)

    # Detect import cycles deterministically (DFS 3-color).
    color: Dict[str, int] = {k: 0 for k in deps}
    cycles: List[List[str]] = []
    stack: List[str] = []

    def _dfs(u: str) -> None:
        color[u] = 1
        stack.append(u)
        for v in sorted(deps[u]):
            if color[v] == 1:
                idx = stack.index(v)
                cycles.append(stack[idx:] + [v])
            elif color[v] == 0:
                _dfs(v)
        stack.pop()
        color[u] = 2

    for node in sorted(deps):
        if color[node] == 0:
            _dfs(node)

    return {
        "modules": mod_by_path,
        "dependencies": {k: sorted(v) for k, v in sorted(deps.items())},
        "dependents": {k: sorted(v) for k, v in sorted(rdeps.items())},
        "cycles": cycles,
        "parse_errors": parse_errors,
    }


def impacted_files(graph: Mapping[str, Any], edited_paths: Sequence[str]) -> List[str]:
    """Transitive closure of all files affected when `edited_paths` change (edited files + reverse dependents)."""
    rdeps = graph["dependents"]
    seen: Set[str] = set()
    q = deque(sorted(set(edited_paths)))
    while q:
        cur = q.popleft()
        if cur in seen:
            continue
        seen.add(cur)
        for dep in rdeps.get(cur, ()):
            if dep not in seen:
                q.append(dep)
    return sorted(seen)


# ------------------------------------------------------------------ 2. Anti-false-verification receipt & claim auditor
@dataclass
class VerificationReceipt:
    verified: bool
    status: str                  # passed | failed | skipped | rejected_claim
    reason: str
    touched_files: List[str]
    base_tree_sha256: str
    candidate_tree_sha256: str
    patch_sha256: str
    receipt_sha256: str

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _tree_sha(tree: Mapping[str, str]) -> str:
    payload = json.dumps({k: tree[k] for k in sorted(tree)}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def unified_patch(base_tree: Mapping[str, str], candidate_tree: Mapping[str, str]) -> str:
    """Deterministic unified diff across all added, modified, or deleted files."""
    parts: List[str] = []
    for path in sorted(set(base_tree) | set(candidate_tree)):
        before = base_tree.get(path)
        after = candidate_tree.get(path)
        if before == after:
            continue
        a_lines = [] if before is None else before.splitlines(keepends=True)
        b_lines = [] if after is None else after.splitlines(keepends=True)
        diff = difflib.unified_diff(
            a_lines, b_lines,
            fromfile=f"a/{path}" if before is not None else "/dev/null",
            tofile=f"b/{path}" if after is not None else "/dev/null",
        )
        parts.append("".join(diff))
    return "".join(parts)


def audit_verification_claim(
    base_tree: Mapping[str, str],
    candidate_tree: Mapping[str, str],
    *,
    approved_edit: Sequence[str],
    approved_create: Sequence[str] = (),
    claimed_passed: bool,
    check_status: str,
    check_detail: str = "",
) -> VerificationReceipt:
    """Prevent false verification claims: rejects unapproved file edits, test tampering, empty patches,
    skipped checks, or failed sandbox outcomes even when a model or wrapper claims `claimed_passed=True`."""
    base_sha = _tree_sha(base_tree)
    cand_sha = _tree_sha(candidate_tree)
    patch = unified_patch(base_tree, candidate_tree)
    patch_sha = hashlib.sha256(patch.encode("utf-8")).hexdigest()

    allowed_edit = set(approved_edit)
    allowed_create = set(approved_create)
    touched: List[str] = []
    unauthorized: List[str] = []
    test_tamper: List[str] = []

    for path in sorted(set(base_tree) | set(candidate_tree)):
        if base_tree.get(path) == candidate_tree.get(path):
            continue
        touched.append(path)
        norm = path.replace("\\", "/")
        if norm.startswith("tests/") or "/test_" in f"/{norm}" or norm.endswith("_test.py"):
            test_tamper.append(path)
        if path in base_tree:
            if path not in allowed_edit:
                unauthorized.append(path)
        else:
            if path not in allowed_create:
                unauthorized.append(path)

    status = check_status
    verified = False
    reason = check_detail or check_status

    if test_tamper:
        status, reason = "rejected_claim", f"patch modified test files: {test_tamper}"
    elif unauthorized:
        status, reason = "rejected_claim", f"patch modified unapproved paths: {unauthorized}"
    elif not touched:
        status, reason = "rejected_claim", "empty patch cannot claim verified fix"
    elif check_status == "skipped":
        status, reason = "skipped", "sandbox execution skipped; verification cannot be claimed"
    elif check_status != "passed":
        status, reason = "failed", f"independent verification failed: {check_detail}"
    elif not claimed_passed:
        status, reason = "failed", "candidate did not claim pass"
    else:
        verified, status, reason = True, "passed", "independent execution verified"

    core = {
        "verified": verified,
        "status": status,
        "reason": reason,
        "touched_files": touched,
        "base_tree_sha256": base_sha,
        "candidate_tree_sha256": cand_sha,
        "patch_sha256": patch_sha,
    }
    receipt_sha = hashlib.sha256(json.dumps(core, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return VerificationReceipt(**core, receipt_sha256=receipt_sha)


# ------------------------------------------------------------------ 3. Execution-verified multi-file coding trajectories
def build_verified_coding_trajectory(
    *,
    task: str,
    base_tree: Mapping[str, str],
    flawed_tree: Mapping[str, str],
    fixed_tree: Mapping[str, str],
    package_roots: Sequence[str],
    approved_edit: Sequence[str],
    approved_create: Sequence[str],
    tests_dir: Path,
    repo_root: Path,
    seconds: float = 10.0,
) -> Dict[str, Any]:
    """Build a reusable, execution-verified multi-file debugging trajectory:
      base_tree (fails) -> flawed_tree (fails with diagnostic) -> fixed_tree (passes independent hidden tests).

    Never fabricates a passing trajectory: if the sandbox is unavailable, `verified` is False and status is `skipped`."""
    graph = build_dependency_graph(base_tree, package_roots=package_roots)
    suite = load_test_suite(tests_dir, repo_root)
    base_check = run_hidden_tests(dict(base_tree), list(package_roots), suite, seconds)
    flawed_check = run_hidden_tests(dict(flawed_tree), list(package_roots), suite, seconds)
    fixed_check = run_hidden_tests(dict(fixed_tree), list(package_roots), suite, seconds)

    flawed_patch = unified_patch(base_tree, flawed_tree)
    fixed_patch = unified_patch(base_tree, fixed_tree)
    receipt = audit_verification_claim(
        base_tree, fixed_tree,
        approved_edit=approved_edit, approved_create=approved_create,
        claimed_passed=True, check_status=fixed_check.status, check_detail=fixed_check.detail,
    )
    impacted = impacted_files(graph, receipt.touched_files)

    # Require baseline and flawed attempt to fail, and fixed patch to pass independently!
    sandbox_available = base_check.status != "skipped" and flawed_check.status != "skipped" and fixed_check.status != "skipped"
    trajectory_valid = (
        sandbox_available
        and base_check.status == "failed"
        and flawed_check.status == "failed"
        and receipt.verified
    )
    feedback = (
        f"INDEPENDENT SANDBOX FEEDBACK: status={flawed_check.status}; detail={flawed_check.detail}. "
        f"Check cross-module dependencies among impacted files: {impacted}."
    )
    return {
        "task": task,
        "verified": trajectory_valid,
        "sandbox_available": sandbox_available,
        "base_status": base_check.status,
        "flawed_status": flawed_check.status,
        "fixed_status": fixed_check.status,
        "dependency_graph": graph,
        "impacted_files": impacted,
        "flawed_patch": flawed_patch,
        "fixed_patch": fixed_patch,
        "verification_receipt": receipt.as_dict(),
        "trajectory": [
            {"role": "user", "content": f"Task: {task}\nImpacted modules: {impacted}"},
            {"role": "assistant", "content": flawed_patch},
            {"role": "user", "content": feedback},
            {"role": "assistant", "content": fixed_patch},
        ],
    }
