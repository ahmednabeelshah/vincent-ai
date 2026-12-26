"""Fail-closed native checkpoint verification and Stage C/F benchmark runner.

Guarantees:
- Never simulates or fabricates native benchmark results.
- Enforces read-only access to the immutable V9B checkpoint directory.
- Verifies SHA-256 digests and sizes against VINCent_COMPLETE.json before and
  after execution (rejecting symlinks and path escapes).
- Supports per-method (Stage C) and per-seed (Stage F) resumable caching.
"""

from __future__ import annotations

import hashlib
import json
import os
import resource
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .cache import ResultCache, make_cache_key

DEFAULT_CONFIRMATION_SEEDS = [131, 151, 173, 193, 211]
REQUIRED_NATIVE_MODULES = ("torch", "safetensors")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def check_native_dependencies() -> Dict[str, Any]:
    missing: List[str] = []
    versions: Dict[str, str] = {}
    for mod in REQUIRED_NATIVE_MODULES:
        try:
            m = __import__(mod)
            versions[mod] = str(getattr(m, "__version__", "unknown"))
        except ImportError:
            missing.append(mod)
    return {
        "ok": len(missing) == 0,
        "missing": missing,
        "versions": versions,
    }


def _extract_expected_files(manifest_data: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Support common VINCent_COMPLETE.json layouts: files dict or list of entries."""
    expected: Dict[str, Dict[str, Any]] = {}
    raw_files = manifest_data.get("files")
    if isinstance(raw_files, dict):
        for name, meta in raw_files.items():
            if isinstance(meta, str):
                expected[str(name)] = {"sha256": meta}
            elif isinstance(meta, dict) and meta.get("sha256"):
                expected[str(name)] = {
                    "sha256": str(meta["sha256"]).lower(),
                    "size": meta.get("size") or meta.get("bytes"),
                }
    elif isinstance(raw_files, list):
        for item in raw_files:
            if isinstance(item, dict) and item.get("name") and item.get("sha256"):
                expected[str(item["name"])] = {
                    "sha256": str(item["sha256"]).lower(),
                    "size": item.get("size") or item.get("bytes"),
                }
    return expected


def verify_checkpoint_inventory(checkpoint_dir: Path | str) -> Dict[str, Any]:
    """Read-only SHA-256 and containment verification of a V9B checkpoint directory."""
    root = Path(checkpoint_dir)
    if not root.exists() or not root.is_dir():
        return {"ok": False, "reason": "CHECKPOINT_DIR_MISSING", "path": str(root)}
    if root.is_symlink():
        return {"ok": False, "reason": "CHECKPOINT_DIR_IS_SYMLINK", "path": str(root)}

    root_resolved = root.resolve()
    manifest_path = root / "VINCent_COMPLETE.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        return {"ok": False, "reason": "MANIFEST_MISSING_OR_SYMLINK", "path": str(manifest_path)}
    if not manifest_path.resolve().is_relative_to(root_resolved):
        return {"ok": False, "reason": "MANIFEST_PATH_ESCAPE", "path": str(manifest_path)}

    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest_data = json.loads(manifest_bytes.decode("utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return {"ok": False, "reason": "MANIFEST_UNREADABLE", "error": type(exc).__name__}

    manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
    expected = _extract_expected_files(manifest_data)
    if not expected:
        return {
            "ok": False,
            "reason": "MANIFEST_EMPTY_FILE_LIST",
            "manifest_sha256": manifest_sha256,
        }

    verified_files: Dict[str, Dict[str, Any]] = {}
    errors: List[str] = []
    for rel_name, meta in sorted(expected.items()):
        rel_path = Path(rel_name)
        if rel_path.is_absolute() or ".." in rel_path.parts:
            errors.append(f"UNSAFE_PATH:{rel_name}")
            continue
        target = root / rel_path
        if target.is_symlink():
            errors.append(f"SYMLINK:{rel_name}")
            continue
        if not target.is_file():
            errors.append(f"MISSING:{rel_name}")
            continue
        if not target.resolve().is_relative_to(root_resolved):
            errors.append(f"PATH_ESCAPE:{rel_name}")
            continue
        st = target.stat()
        exp_size = meta.get("size")
        if exp_size is not None and int(st.st_size) != int(exp_size):
            errors.append(f"SIZE_MISMATCH:{rel_name}")
            continue
        digest = sha256_file(target)
        if digest != meta["sha256"]:
            errors.append(f"SHA256_MISMATCH:{rel_name}")
            continue
        verified_files[rel_name] = {"size": st.st_size, "sha256": digest}

    if errors:
        return {
            "ok": False,
            "reason": "INVENTORY_VERIFICATION_FAILED",
            "manifest_sha256": manifest_sha256,
            "errors": errors,
        }

    fingerprint_blob = json.dumps(verified_files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    inventory_fingerprint = hashlib.sha256(fingerprint_blob).hexdigest()
    return {
        "ok": True,
        "manifest_sha256": manifest_sha256,
        "inventory_fingerprint": inventory_fingerprint,
        "file_count": len(verified_files),
        "total_bytes": sum(v["size"] for v in verified_files.values()),
        "files": verified_files,
    }


def _peak_rss_bytes() -> int:
    # ru_maxrss is KiB on Linux
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


# Callback signatures for real native execution (supplied on Databricks CPU)
MethodBenchmarkFn = Callable[[str, Path, int], Dict[str, Any]]
StackSeedTrainFn = Callable[[List[str], Path, int, bool], Dict[str, Any]]


def run_stage_c_native_methods(
    *,
    method_ids: List[str],
    checkpoint_dir: Optional[str],
    cache: ResultCache,
    source_digest: str,
    seed: int,
    resume: bool,
    method_runner: Optional[MethodBenchmarkFn] = None,
    require_deps: bool = True,
) -> Dict[str, Any]:
    """Execute Stage C real native method benchmarks with read-only custody checks."""
    if not checkpoint_dir:
        return {
            "status": "BLOCKED_NO_NATIVE_CHECKPOINT",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": None,
            "reason": "No read-only V9B checkpoint directory supplied.",
            "eligible_methods": list(method_ids),
        }

    if require_deps:
        deps = check_native_dependencies()
        if not deps["ok"]:
            return {
                "status": "BLOCKED_MISSING_NATIVE_DEPS",
                "actual_model": False,
                "measured": False,
                "parent_unchanged": None,
                "missing_dependencies": deps["missing"],
                "reason": "Required native packages missing; refusing to simulate Stage C.",
            }

    ckpt_path = Path(checkpoint_dir)
    pre_inv = verify_checkpoint_inventory(ckpt_path)
    if not pre_inv["ok"]:
        return {
            "status": "BLOCKED_CHECKPOINT_VERIFY_FAILED",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": None,
            "verification": pre_inv,
        }

    if method_runner is None:
        return {
            "status": "BLOCKED_NO_NATIVE_EXECUTOR",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": True,
            "manifest_sha256": pre_inv["manifest_sha256"],
            "inventory_fingerprint": pre_inv["inventory_fingerprint"],
            "verified_file_count": pre_inv["file_count"],
            "queued_methods": list(method_ids),
            "reason": "Checkpoint verified read-only, but no native model_loader/method_runner was attached; refusing to fabricate metrics.",
        }

    results: Dict[str, Dict[str, Any]] = {}
    summary = {"MEASURED_OK": 0, "FAILED": 0, "CACHE_HIT": 0}
    manifest_sha = pre_inv["manifest_sha256"]

    for mid in method_ids:
        key = make_cache_key(
            mid, "C", {"manifest_sha256": manifest_sha}, seed=seed,
            source_digest=source_digest, hardware_profile="native_cpu",
        )
        if resume:
            cached = cache.get(key)
            if cached is not None and cached.get("actual_model") is True and cached.get("measured") is True:
                results[mid] = cached
                summary["CACHE_HIT"] += 1
                continue

        t0 = time.perf_counter()
        try:
            raw = method_runner(mid, ckpt_path, seed)
            if not raw.get("actual_model") or not raw.get("measured"):
                raise ValueError("method_runner must return actual_model=True and measured=True")
            rec = {
                **raw,
                "method_id": mid,
                "stage": "C",
                "seed": seed,
                "manifest_sha256": manifest_sha,
                "elapsed_s": round(time.perf_counter() - t0, 4),
                "peak_rss_bytes": _peak_rss_bytes(),
                "status": raw.get("status", "MEASURED_OK"),
            }
            cache.put(key, rec)
            results[mid] = rec
            summary["MEASURED_OK"] += 1
        except Exception as exc:
            rec = {
                "method_id": mid,
                "stage": "C",
                "seed": seed,
                "status": "FAILED",
                "actual_model": False,
                "measured": False,
                "error_type": type(exc).__name__,
                "error": str(exc)[:300],
            }
            results[mid] = rec
            summary["FAILED"] += 1

    post_inv = verify_checkpoint_inventory(ckpt_path)
    parent_unchanged = bool(
        post_inv.get("ok") and post_inv.get("inventory_fingerprint") == pre_inv["inventory_fingerprint"]
    )
    if not parent_unchanged:
        return {
            "status": "CHECKPOINT_MUTATION_DETECTED",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": False,
            "pre_fingerprint": pre_inv["inventory_fingerprint"],
            "post_fingerprint": post_inv.get("inventory_fingerprint"),
            "results": results,
        }

    overall = "COMPLETED" if summary["FAILED"] == 0 else "PARTIAL_WITH_FAILURES"
    return {
        "status": overall,
        "actual_model": (summary["MEASURED_OK"] + summary["CACHE_HIT"]) > 0,
        "measured": (summary["MEASURED_OK"] + summary["CACHE_HIT"]) > 0,
        "parent_unchanged": True,
        "manifest_sha256": manifest_sha,
        "inventory_fingerprint": pre_inv["inventory_fingerprint"],
        "summary_counts": summary,
        "results": results,
    }


def run_stage_f_five_seed_confirmation(
    *,
    promoted_stacks: List[Dict[str, Any]],
    checkpoint_dir: Optional[str],
    cache: ResultCache,
    source_digest: str,
    seeds: Optional[List[int]] = None,
    retention_eps: float = 0.05,
    resume: bool = True,
    stack_runner: Optional[StackSeedTrainFn] = None,
    require_deps: bool = True,
) -> Dict[str, Any]:
    """Run matched-control 5-seed confirmation with per-seed resumability and retention gate."""
    confirm_seeds = list(seeds or DEFAULT_CONFIRMATION_SEEDS)
    if len(confirm_seeds) != 5:
        raise ValueError("Stage F requires exactly 5 confirmation seeds")

    if not checkpoint_dir:
        return {
            "status": "BLOCKED_NO_NATIVE_CHECKPOINT",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": None,
            "confirmation_seeds": confirm_seeds,
            "matched_control_required": True,
            "retention_gate": f"candidate_ret_ce <= control_ret_ce + {retention_eps}",
            "queued_stacks": [s["stack_id"] for s in promoted_stacks],
            "reason": "No read-only V9B checkpoint directory supplied; refusing to simulate Stage F.",
        }

    if require_deps:
        deps = check_native_dependencies()
        if not deps["ok"]:
            return {
                "status": "BLOCKED_MISSING_NATIVE_DEPS",
                "actual_model": False,
                "measured": False,
                "parent_unchanged": None,
                "missing_dependencies": deps["missing"],
                "confirmation_seeds": confirm_seeds,
            }

    ckpt_path = Path(checkpoint_dir)
    pre_inv = verify_checkpoint_inventory(ckpt_path)
    if not pre_inv["ok"]:
        return {
            "status": "BLOCKED_CHECKPOINT_VERIFY_FAILED",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": None,
            "verification": pre_inv,
        }

    if stack_runner is None:
        return {
            "status": "BLOCKED_NO_NATIVE_EXECUTOR",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": True,
            "manifest_sha256": pre_inv["manifest_sha256"],
            "inventory_fingerprint": pre_inv["inventory_fingerprint"],
            "confirmation_seeds": confirm_seeds,
            "queued_stacks": [s["stack_id"] for s in promoted_stacks],
            "reason": "Checkpoint verified read-only, but no native stack_runner was attached; refusing to fabricate 5-seed results.",
        }

    manifest_sha = pre_inv["manifest_sha256"]
    stack_reports: Dict[str, Dict[str, Any]] = {}
    any_failure = False

    for stack in promoted_stacks:
        sid = stack["stack_id"]
        methods = list(stack["methods"])
        seed_rows: List[Dict[str, Any]] = []
        cache_hits = 0
        failed_seeds = 0

        for s in confirm_seeds:
            key = make_cache_key(
                sid, "F", {"methods": methods, "manifest_sha256": manifest_sha, "retention_eps": retention_eps},
                seed=s, source_digest=source_digest, hardware_profile="native_cpu",
            )
            if resume:
                cached = cache.get(key)
                if cached is not None and cached.get("actual_model") is True and cached.get("measured") is True:
                    seed_rows.append(cached)
                    cache_hits += 1
                    continue
            try:
                ctrl = stack_runner([], ckpt_path, s, True)
                cand = stack_runner(methods, ckpt_path, s, False)
                for lbl, out in (("control", ctrl), ("candidate", cand)):
                    if not out.get("actual_model") or not out.get("measured"):
                        raise ValueError(f"{lbl} run did not return actual_model=True and measured=True")
                ret_delta = float(cand["ret_ce"]) - float(ctrl["ret_ce"])
                eval_ce_delta = float(cand["eval_ce"]) - float(ctrl["eval_ce"])
                speedup = (
                    float(ctrl["s_per_step"]) / max(float(cand["s_per_step"]), 1e-9)
                    if "s_per_step" in ctrl and "s_per_step" in cand
                    else None
                )
                row = {
                    "stack_id": sid,
                    "seed": s,
                    "stage": "F",
                    "actual_model": True,
                    "measured": True,
                    "control": ctrl,
                    "candidate": cand,
                    "ret_ce_delta": round(ret_delta, 6),
                    "eval_ce_delta": round(eval_ce_delta, 6),
                    "measured_step_speedup": round(speedup, 4) if speedup is not None else None,
                    "retention_pass": ret_delta <= retention_eps,
                    "status": "PASS" if ret_delta <= retention_eps else "REJECT_RETENTION",
                }
                cache.put(key, row)
                seed_rows.append(row)
            except Exception as exc:
                failed_seeds += 1
                any_failure = True
                seed_rows.append({
                    "stack_id": sid,
                    "seed": s,
                    "stage": "F",
                    "actual_model": False,
                    "measured": False,
                    "status": "FAILED",
                    "error_type": type(exc).__name__,
                    "error": str(exc)[:300],
                })

        all_passed = (
            failed_seeds == 0
            and len(seed_rows) == 5
            and all(r.get("retention_pass") is True for r in seed_rows)
        )
        mean_eval_delta = (
            round(sum(r["eval_ce_delta"] for r in seed_rows if "eval_ce_delta" in r) / max(1, sum(1 for r in seed_rows if "eval_ce_delta" in r)), 6)
            if any("eval_ce_delta" in r for r in seed_rows)
            else None
        )
        mean_ret_delta = (
            round(sum(r["ret_ce_delta"] for r in seed_rows if "ret_ce_delta" in r) / max(1, sum(1 for r in seed_rows if "ret_ce_delta" in r)), 6)
            if any("ret_ce_delta" in r for r in seed_rows)
            else None
        )
        stack_reports[sid] = {
            "methods": methods,
            "seeds_completed": sum(1 for r in seed_rows if r.get("measured") is True),
            "seeds_required": 5,
            "cache_hits": cache_hits,
            "failed_seeds": failed_seeds,
            "mean_eval_ce_delta": mean_eval_delta,
            "mean_ret_ce_delta": mean_ret_delta,
            "retention_gate_passed_all_5_seeds": all_passed,
            "promotion_allowed": False,  # Always requires independent acceptance
            "seed_rows": seed_rows,
        }

    post_inv = verify_checkpoint_inventory(ckpt_path)
    parent_unchanged = bool(
        post_inv.get("ok") and post_inv.get("inventory_fingerprint") == pre_inv["inventory_fingerprint"]
    )
    if not parent_unchanged:
        return {
            "status": "CHECKPOINT_MUTATION_DETECTED",
            "actual_model": False,
            "measured": False,
            "parent_unchanged": False,
            "stack_reports": stack_reports,
        }

    return {
        "status": "COMPLETED" if not any_failure else "PARTIAL_WITH_FAILURES",
        "actual_model": True,
        "measured": True,
        "parent_unchanged": True,
        "manifest_sha256": manifest_sha,
        "inventory_fingerprint": pre_inv["inventory_fingerprint"],
        "confirmation_seeds": confirm_seeds,
        "retention_eps": retention_eps,
        "promotion_allowed": False,
        "stack_reports": stack_reports,
    }
