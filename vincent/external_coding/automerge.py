"""Controlled autonomous self-modification, auto-merge, and rollback gates.

Enforces strict owner boundaries:
- Never modifies credentials, workflows, security/verification gates, checkpoints,
  neural weights, production infrastructure, or test files automatically.
- Requires independent acceptance test validation (generated blind to the
  candidate patch) plus OS-isolated (docker-network-none-read-only) baseline
  and candidate execution receipts.
- Supports clean --no-ff merge with audit trailers and automatic git revert
  rollback on post-merge regression.
"""
from __future__ import annotations

import ast
import hashlib
import re
import subprocess
from pathlib import PurePosixPath
from pathlib import Path
from typing import Any, Mapping, Sequence

from .client import CodingEngineError

PROTECTED_EXACT = frozenset({
    "AGENTS.md",
    "CLAUDE.md",
    "HANDOFF.md",
    "vercel.json",
    "owner-policy.json",
    "inferaft-quota.json",
    "requirements.txt",
    "requirements-gpu.txt",
    "benchmarks.yaml",
    "licenses.yaml",
    "vincent/checkpoint_sync.py",
    "vincent/native_expansion.py",
    "vincent/progressive_unfreeze.py",
    "scripts/vercel_release_guard.py",
    "scripts/vincent_autonomy.py",
    "scripts/vincent_controller.py",
})

PROTECTED_PREFIXES = (
    ".github/",
    "vincent/external_coding/",
    "vincent/security/",
    "vincent/neural_fusion/",
    "configs/",
    "data/",
    "deploy/",
    "tests/",
    "scripts/vincent_native_v9b",
)

PROTECTED_SUFFIXES = (
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".gguf",
    ".npz",
    ".npy",
    ".ckpt",
    ".onnx",
    ".pem",
    ".key",
    ".env",
)

_FORBIDDEN_TEST_IMPORTS = frozenset({
    "socket", "requests", "urllib", "http", "ftplib", "smtplib", "subprocess",
    "ctypes", "multiprocessing", "pickle", "marshal", "runpy", "webbrowser",
    "pty", "shutil", "signal",
})

_FORBIDDEN_TEST_CALLS = frozenset({
    "eval", "exec", "compile", "__import__", "breakpoint", "input", "open",
})

_FORBIDDEN_TEST_ATTR_CALLS = frozenset({
    "system", "popen", "remove", "unlink", "rmtree", "rmdir", "mkdir", "makedirs",
    "write_text", "write_bytes", "chmod", "chown",
})


def _normalize_rel_path(path: str) -> str:
    text = str(path or "").replace("\\", "/").strip()
    if text.startswith("./"):
        text = text[2:]
    return text


def is_protected_path(path: str) -> bool:
    """Return True if path requires explicit human approval and may never auto-merge."""
    norm = _normalize_rel_path(path)
    if not norm or norm.startswith("/") or ".." in PurePosixPath(norm).parts:
        return True
    if norm in PROTECTED_EXACT:
        return True
    if any(norm.startswith(prefix) for prefix in PROTECTED_PREFIXES):
        return True
    lower = norm.lower()
    if any(lower.endswith(suffix) for suffix in PROTECTED_SUFFIXES):
        return True
    basename = PurePosixPath(norm).name.lower()
    if basename.startswith(".env") or "secret" in basename or "credential" in basename:
        return True
    return False


def is_low_risk_path(path: str) -> bool:
    """Only non-protected public Python modules under vincent/ qualify for auto-merge."""
    norm = _normalize_rel_path(path)
    if is_protected_path(norm):
        return False
    return norm.startswith("vincent/") and norm.endswith(".py")


def count_patch_changed_lines(patch: str) -> int:
    """Count added + removed content lines in a unified diff."""
    count = 0
    for line in str(patch or "").splitlines():
        if line.startswith(("+++", "---", "@@", "diff ", "index ")):
            continue
        if line.startswith("+") or line.startswith("-"):
            count += 1
    return count


def validate_acceptance_test_source(source: str, editable_paths: Sequence[str]) -> str:
    """Strictly validate an independently generated acceptance test without executing it."""
    text = str(source or "")
    if not text.strip():
        raise CodingEngineError("Independent acceptance test source is empty")
    if len(text.encode("utf-8")) > 64_000:
        raise CodingEngineError("Independent acceptance test exceeds 64KB limit")
    try:
        tree = ast.parse(text, filename="acceptance_test.py")
    except SyntaxError as exc:
        raise CodingEngineError(f"Independent acceptance test syntax error: {exc.msg} at line {exc.lineno}") from None

    target_modules = {
        _normalize_rel_path(p)[:-3].replace("/", ".")
        for p in editable_paths
        if _normalize_rel_path(p).startswith("vincent/") and _normalize_rel_path(p).endswith(".py")
    }
    imported_modules: set[str] = set()
    test_funcs: list[str] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_TEST_IMPORTS:
                    raise CodingEngineError(f"Acceptance test forbidden import: {alias.name}")
                imported_modules.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            root = module.split(".")[0]
            if root in _FORBIDDEN_TEST_IMPORTS:
                raise CodingEngineError(f"Acceptance test forbidden import-from: {module}")
            if module:
                imported_modules.add(module)
                for alias in node.names:
                    imported_modules.add(f"{module}.{alias.name}")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_TEST_CALLS:
                raise CodingEngineError(f"Acceptance test forbidden call: {node.func.id}")
            if isinstance(node.func, ast.Attribute) and node.func.attr in _FORBIDDEN_TEST_ATTR_CALLS:
                raise CodingEngineError(f"Acceptance test forbidden attribute call: {node.func.attr}")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"):
            test_funcs.append(node.name)

    if not test_funcs:
        raise CodingEngineError("Independent acceptance test must define at least one test_* function")
    if target_modules and not any(
        imp == mod or imp.startswith(mod + ".") or mod.startswith(imp + ".")
        for imp in imported_modules
        for mod in target_modules
        if imp.startswith("vincent.")
    ):
        raise CodingEngineError("Independent acceptance test does not import any target module")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def evaluate_automerge_eligibility(
    candidate: Mapping[str, Any],
    test_result: Mapping[str, Any],
    policy: Mapping[str, Any] | None,
    quota_snapshot: Mapping[str, Any] | None,
    *,
    max_patch_lines: int = 200,
    patch_text: str | None = None,
    require_os_isolation: bool = True,
) -> dict[str, Any]:
    """Fail-closed gate determining whether a tested candidate may auto-merge to main."""
    reasons: list[str] = []
    improvement_evidence: str | None = None

    if not isinstance(policy, dict) or policy.get("enabled") is not True:
        reasons.append("POLICY_DISABLED_OR_MISSING")
    if not isinstance(policy, dict) or policy.get("auto_merge_low_risk") is not True:
        reasons.append("AUTO_MERGE_POLICY_NOT_ENABLED")
    if isinstance(policy, dict) and policy.get("owner_authorized") is not True:
        reasons.append("OWNER_AUTHORIZATION_MISSING")

    if isinstance(policy, dict):
        cfg_limit = policy.get("max_patch_lines")
        if isinstance(cfg_limit, int) and not isinstance(cfg_limit, bool) and 1 <= cfg_limit <= 500:
            max_patch_lines = min(max_patch_lines, cfg_limit)

    changed_paths = candidate.get("changed_paths")
    if not isinstance(changed_paths, list) or not changed_paths:
        reasons.append("NO_CHANGED_PATHS")
    else:
        for path in changed_paths:
            if is_protected_path(str(path)):
                reasons.append(f"PROTECTED_PATH:{path}")
            elif not is_low_risk_path(str(path)):
                reasons.append(f"NON_LOW_RISK_PATH:{path}")

    if patch_text is not None:
        line_count = count_patch_changed_lines(patch_text)
        if line_count <= 0:
            reasons.append("EMPTY_PATCH")
        elif line_count > max_patch_lines:
            reasons.append(f"PATCH_TOO_LARGE:{line_count}>{max_patch_lines}")

    if candidate.get("status") != "AWAITING_ISOLATED_TEST":
        reasons.append("CANDIDATE_STATUS_INVALID")
    if candidate.get("review_verdict") != "PASS":
        reasons.append("INDEPENDENT_REVIEW_NOT_PASSED")

    if test_result.get("passed") is not True:
        reasons.append("TEST_SUITE_NOT_PASSED")
    if (test_result.get("test") or {}).get("returncode") != 0:
        reasons.append("CANDIDATE_TEST_RETURNCODE_NONZERO")

    for field in ("task_id", "fingerprint", "patch_sha256", "base_sha"):
        if not candidate.get(field) or test_result.get(field) != candidate.get(field):
            reasons.append(f"RECEIPT_MISMATCH:{field}")
    if sorted(test_result.get("changed_paths") or []) != sorted(changed_paths or []):
        reasons.append("RECEIPT_MISMATCH:changed_paths")

    os_iso = (test_result.get("test") or {}).get("os_isolation")
    if require_os_isolation and os_iso != "docker-network-none-read-only":
        reasons.append("MISSING_OS_SANDBOX_ISOLATION")

    # Quota safety check (fail closed).
    if not isinstance(quota_snapshot, dict):
        reasons.append("QUOTA_SNAPSHOT_MISSING")
    else:
        if quota_snapshot.get("billing_blocked") is True:
            reasons.append("QUOTA_BILLING_BLOCKED")
        if quota_snapshot.get("quota_basis") in ("TELEMETRY_MALFORMED", "TELEMETRY_REQUIRED", "PROVIDER_LIMIT_BELOW_RESERVE"):
            reasons.append(f"QUOTA_UNSAFE:{quota_snapshot.get('quota_basis')}")
        if quota_snapshot.get("error_code") in (
            "QUOTA_STATE_UNAVAILABLE", "QUOTA_UNKNOWN_FAIL_CLOSED", "BILLING_REQUIRED"
        ):
            reasons.append(f"QUOTA_ERROR:{quota_snapshot.get('error_code')}")

    # Measurable improvement check: require verified baseline AND candidate receipt.
    acceptance = test_result.get("acceptance_test_receipt")
    if isinstance(acceptance, dict) and acceptance.get("blind_to_candidate") is True:
        acc_iso = acceptance.get("os_isolation")
        acc_sha = str(acceptance.get("acceptance_test_sha256") or "")
        iso_ok = (not require_os_isolation) or (acc_iso == "docker-network-none-read-only")
        if (
            iso_ok
            and re.fullmatch(r"[a-f0-9]{64}", acc_sha)
            and acceptance.get("baseline_passed") is False
            and isinstance(acceptance.get("baseline_returncode"), int)
            and acceptance.get("baseline_returncode") not in (0, -1, -9)
            and acceptance.get("candidate_passed") is True
            and acceptance.get("candidate_returncode") == 0
        ):
            improvement_evidence = f"INDEPENDENT_ACCEPTANCE_FIXED:{acc_sha[:12]}"

    if improvement_evidence is None:
        research_exp = test_result.get("research_experiment")
        if isinstance(research_exp, dict) and research_exp.get("passed") is True:
            verdict = research_exp.get("verdict")
            if verdict in ("REPRODUCIBLE_REGRESSION_FIXED", "MEASURED_TEST_WORKLOAD_SPEEDUP"):
                improvement_evidence = str(verdict)

    if improvement_evidence is None:
        bench = test_result.get("benchmark")
        if isinstance(bench, dict) and bench.get("passed") is True:
            delta = (bench.get("comparison") or {}).get("throughput_change_percent")
            if isinstance(delta, (int, float)) and delta >= 2.0:
                improvement_evidence = f"BENCHMARK_SPEEDUP:{delta:.2f}%"

    if improvement_evidence is None:
        reasons.append("NO_MEASURABLE_IMPROVEMENT_RECEIPT")

    return {
        "eligible": len(reasons) == 0,
        "reasons": reasons,
        "improvement_evidence": improvement_evidence,
    }


def _git(repo: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["git", *args], cwd=repo, text=True, capture_output=True, check=False)


def attempt_auto_merge(
    repo: Path,
    candidate: Mapping[str, Any],
    test_result: Mapping[str, Any],
    published: Mapping[str, Any],
    policy: Mapping[str, Any] | None,
    quota_snapshot: Mapping[str, Any] | None,
    *,
    target_branch: str = "main",
    patch_text: str | None = None,
    blocked_patches: Sequence[str] = (),
    require_os_isolation: bool = True,
    push: bool = True,
) -> dict[str, Any]:
    """Merge an eligible low-risk candidate branch cleanly onto target_branch with audit trailers."""
    repo = Path(repo).resolve()
    patch_sha = str(candidate.get("patch_sha256") or "")
    if patch_sha and patch_sha in set(blocked_patches):
        return {"status": "NOT_ELIGIBLE", "reasons": ["PATCH_PREVIOUSLY_ROLLED_BACK"]}
    if published.get("status") != "TESTED_CANDIDATE_PUSHED":
        return {"status": "NOT_ELIGIBLE", "reasons": ["CANDIDATE_NOT_PUBLISHED"]}

    verdict = evaluate_automerge_eligibility(
        candidate,
        test_result,
        policy,
        quota_snapshot,
        patch_text=patch_text,
        require_os_isolation=require_os_isolation,
    )
    if not verdict["eligible"]:
        return {"status": "NOT_ELIGIBLE", "reasons": verdict["reasons"]}

    branch = str(published.get("branch") or "")
    cand_commit = str(published.get("commit_sha") or "")
    if not branch or not re.fullmatch(r"[a-f0-9]{40}", cand_commit):
        return {"status": "NOT_ELIGIBLE", "reasons": ["INVALID_PUBLISHED_METADATA"]}

    if push:
        fetch = _git(repo, "fetch", "origin", target_branch, branch)
        if fetch.returncode:
            return {"status": "MERGE_HOLD", "reasons": ["GIT_FETCH_FAILED"], "detail": fetch.stderr[-500:]}
        checkout = _git(repo, "checkout", "-B", target_branch, f"origin/{target_branch}")
    else:
        checkout = _git(repo, "checkout", target_branch)
    if checkout.returncode:
        return {"status": "MERGE_HOLD", "reasons": ["CHECKOUT_TARGET_FAILED"], "detail": checkout.stderr[-500:]}

    parent_sha_proc = _git(repo, "rev-parse", "HEAD")
    if parent_sha_proc.returncode:
        return {"status": "MERGE_HOLD", "reasons": ["REV_PARSE_FAILED"]}
    parent_sha = parent_sha_proc.stdout.strip()

    merge_ref = cand_commit
    merge_proc = _git(
        repo,
        "-c", "user.name=Vincent Autonomous Improver",
        "-c", "user.email=vincent-ai@users.noreply.github.com",
        "merge", "--no-ff", "--no-commit", merge_ref,
    )
    if merge_proc.returncode:
        _git(repo, "merge", "--abort")
        return {"status": "MERGE_HOLD", "reasons": ["MERGE_CONFLICT"], "detail": (merge_proc.stderr or merge_proc.stdout)[-500:]}

    diff_names = _git(repo, "diff", "--cached", "--name-only")
    staged = [p for p in diff_names.stdout.splitlines() if p.strip()]
    if not staged or any(not is_low_risk_path(p) for p in staged):
        _git(repo, "merge", "--abort")
        return {"status": "NOT_ELIGIBLE", "reasons": ["STAGED_PROTECTED_OR_NON_LOW_RISK_PATH"]}
    if sorted(staged) != sorted(candidate.get("changed_paths") or []):
        _git(repo, "merge", "--abort")
        return {"status": "NOT_ELIGIBLE", "reasons": ["STAGED_PATHS_MISMATCH_CANDIDATE"]}

    diff_check = _git(repo, "diff", "--cached", "--check")
    if diff_check.returncode:
        _git(repo, "merge", "--abort")
        return {"status": "MERGE_HOLD", "reasons": ["DIFF_CHECK_FAILED"]}

    task_id = str(candidate.get("task_id") or "")
    provider = str(candidate.get("primary_provider") or "inferaft")
    evidence = str(verdict["improvement_evidence"] or "")
    commit_msg = (
        f"Auto-merge verified improvement: {task_id}\n\n"
        f"Vincent-Auto-Merge: true\n"
        f"Task-ID: {task_id}\n"
        f"Patch-SHA256: {patch_sha}\n"
        f"Base-SHA: {candidate.get('base_sha')}\n"
        f"Candidate-Commit: {cand_commit}\n"
        f"Parent-SHA: {parent_sha}\n"
        f"Provider: {provider}\n"
        f"Improvement-Evidence: {evidence}\n"
    )
    commit_proc = _git(
        repo,
        "-c", "user.name=Vincent Autonomous Improver",
        "-c", "user.email=vincent-ai@users.noreply.github.com",
        "commit", "-m", commit_msg,
    )
    if commit_proc.returncode:
        _git(repo, "merge", "--abort")
        return {"status": "MERGE_HOLD", "reasons": ["MERGE_COMMIT_FAILED"], "detail": commit_proc.stderr[-500:]}

    merge_commit = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if push:
        push_proc = _git(repo, "push", "origin", target_branch)
        if push_proc.returncode:
            _git(repo, "reset", "--hard", parent_sha)
            return {"status": "MERGE_HOLD", "reasons": ["GIT_PUSH_FAILED"], "detail": push_proc.stderr[-500:]}

    return {
        "status": "AUTO_MERGED",
        "task_id": task_id,
        "merge_commit": merge_commit,
        "parent_sha": parent_sha,
        "candidate_commit": cand_commit,
        "candidate_branch": branch,
        "patch_sha256": patch_sha,
        "improvement_evidence": evidence,
        "changed_paths": staged,
        "provider": provider,
    }


def rollback_commit(
    repo: Path,
    merge_commit: str,
    *,
    reason: str,
    target_branch: str = "main",
    push: bool = True,
) -> dict[str, Any]:
    """Automatically revert a defective Vincent auto-merge commit on target_branch."""
    repo = Path(repo).resolve()
    if not re.fullmatch(r"[a-f0-9]{40}", str(merge_commit or "")):
        raise CodingEngineError("Invalid merge commit SHA for rollback")

    if push:
        fetch = _git(repo, "fetch", "origin", target_branch)
        if fetch.returncode:
            raise CodingEngineError("Failed to fetch target branch for rollback")
        _git(repo, "checkout", "-B", target_branch, f"origin/{target_branch}")
    else:
        _git(repo, "checkout", target_branch)

    # Confirm the commit is a merge commit (-m 1) or single-parent commit.
    parents_proc = _git(repo, "rev-list", "--parents", "-n", "1", merge_commit)
    if parents_proc.returncode:
        raise CodingEngineError("Rollback target commit not found")
    parents = parents_proc.stdout.strip().split()[1:]
    revert_args = ["revert", "--no-edit", "--no-commit"]
    if len(parents) > 1:
        revert_args.extend(["-m", "1"])
    revert_args.append(merge_commit)

    revert_proc = _git(repo, *revert_args)
    if revert_proc.returncode:
        _git(repo, "revert", "--abort")
        return {
            "status": "ROLLBACK_HOLD",
            "reverted": merge_commit,
            "reason": f"REVERT_CONFLICT: {reason}",
        }

    staged = [p for p in _git(repo, "diff", "--cached", "--name-only").stdout.splitlines() if p.strip()]
    if any(is_protected_path(p) for p in staged):
        _git(repo, "revert", "--abort")
        return {
            "status": "ROLLBACK_HOLD",
            "reverted": merge_commit,
            "reason": "ROLLBACK_WOULD_TOUCH_PROTECTED_PATH",
        }

    msg = (
        f"Auto-rollback defective merge {merge_commit[:12]}\n\n"
        f"Vincent-Auto-Rollback: true\n"
        f"Reverted-Commit: {merge_commit}\n"
        f"Reason: {str(reason)[:300]}\n"
    )
    commit_proc = _git(
        repo,
        "-c", "user.name=Vincent Autonomous Improver",
        "-c", "user.email=vincent-ai@users.noreply.github.com",
        "commit", "-m", msg,
    )
    if commit_proc.returncode:
        _git(repo, "revert", "--abort")
        return {"status": "ROLLBACK_HOLD", "reverted": merge_commit, "reason": "ROLLBACK_COMMIT_FAILED"}

    revert_commit = _git(repo, "rev-parse", "HEAD").stdout.strip()
    if push:
        push_proc = _git(repo, "push", "origin", target_branch)
        if push_proc.returncode:
            return {"status": "ROLLBACK_HOLD", "reverted": merge_commit, "reason": "ROLLBACK_PUSH_FAILED"}

    return {
        "status": "AUTO_ROLLED_BACK",
        "reverted": merge_commit,
        "revert_commit": revert_commit,
        "changed_paths": staged,
        "reason": reason,
    }
