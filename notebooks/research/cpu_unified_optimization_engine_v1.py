# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent AI - Unified Hardware Optimization Engine (CPU Research Notebook v1)
# MAGIC
# MAGIC Resumable Databricks CPU execution route for Stages A through G.
# MAGIC - Strict INR 0 policy: CPU-only, zero GPU, zero paid APIs, zero checkpoint mutation.
# MAGIC - Preserves immutable V9B parent (`617,426,443` semantic coefficients, `27` banks, `56` blocks).
# MAGIC - Uses read-only Unity Catalog Volume path for `VINCent_COMPLETE.json` SHA-256 verification before and after execution.
# MAGIC - Refuses to execute on public GitHub Actions runners or simulate Stage C / Stage F results.

# COMMAND ----------

# MAGIC %uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu

# COMMAND ----------

# MAGIC %uv pip install numpy==2.2.6 numba==0.61.2 llvmlite==0.44.0 safetensors==0.7.0 packaging==25.0

# COMMAND ----------

try:
    dbutils.library.restartPython()  # type: ignore[name-defined]
except NameError:
    pass

# COMMAND ----------

import json
import os
import resource
import sys
import tempfile
import time
from pathlib import Path

# COMMAND ----------

def _get_param(name: str, default: str) -> str:
    try:
        return dbutils.widgets.get(name)  # type: ignore[name-defined]
    except Exception:
        return os.environ.get(name, default)

def _exit_notebook(payload: dict) -> None:
    text = json.dumps(payload, sort_keys=True, allow_nan=False)
    print(text)
    try:
        dbutils.notebook.exit(text)  # type: ignore[name-defined]
    except NameError:
        pass

start_monotonic = time.monotonic()
notebook_name = "UNIFIED_OPTIMIZATION_ENGINE_CPU_V1"

# Fail closed if accidentally launched on a public GitHub Actions runner.
if os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("VINCENT_CPU_PROFILE") == "github-public":
    _exit_notebook({
        "status": f"{notebook_name}_HOLD_PUBLIC_RUNNER",
        "execution_device": "cpu",
        "actual_model": False,
        "promotion_allowed": False,
        "quality_claim_allowed": False,
        "reason": "Private native checkpoint notebook may not execute on public GitHub Actions runners.",
    })
    raise SystemExit(0)

# Enforce deterministic CPU-only thread limits and disable GPU visibility.
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["NUMBA_NUM_THREADS"] = "4"
os.environ["NUMBA_THREADING_LAYER"] = "workqueue"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(_get_param("VINCENT_REPO_ROOT", str(Path.cwd()))).resolve()
CHECKPOINT_DIR = _get_param(
    "VINCENT_READONLY_CHECKPOINT_DIR",
    "/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b",
)
PERSISTENT_CACHE_DIR = _get_param("VINCENT_OPT_CACHE_DIR", "").strip()
STAGES = _get_param("VINCENT_OPT_STAGES", "A,B,C,D,E,F,G")
SOURCE_DIGEST = _get_param("VINCENT_SOURCE_DIGEST", "research/unified-hardware-optimization-engine-20261226")
SEED = int(_get_param("VINCENT_OPT_SEED", "0"))
RETENTION_EPS = float(_get_param("VINCENT_RETENTION_EPS", "0.05"))
CONFIRMATION_SEEDS = [131, 151, 173, 193, 211]

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# COMMAND ----------

from vincent.optimization_engine import (
    EngineConfig,
    NativeExecutionConfig,
    UnifiedOptimizationEngine,
    build_compatibility_matrix,
    build_default_native_runners,
    build_master_registry,
    build_source_coverage_audit,
    check_native_dependencies,
    render_markdown_report,
    validate_registry,
    verify_checkpoint_inventory,
)

deps = check_native_dependencies()
registry = build_master_registry()
errors = validate_registry(registry)
if errors:
    _exit_notebook({
        "status": f"{notebook_name}_HOLD_REGISTRY_INVALID",
        "execution_device": "cpu",
        "actual_model": False,
        "promotion_allowed": False,
        "quality_claim_allowed": False,
        "errors": errors,
    })
    raise RuntimeError(f"Registry validation failed: {errors}")

# Verify read-only checkpoint inventory before touching any stage that expects native weights.
ckpt_dir_arg = CHECKPOINT_DIR if Path(CHECKPOINT_DIR).is_dir() else None
pre_verify = verify_checkpoint_inventory(ckpt_dir_arg) if ckpt_dir_arg else {"ok": False, "reason": "CHECKPOINT_DIR_MISSING"}

# Use persistent cache directory if explicitly provided; otherwise use a private 0700 ephemeral temp dir.
temp_ctx = None
if PERSISTENT_CACHE_DIR:
    cache_path = Path(PERSISTENT_CACHE_DIR)
    cache_path.mkdir(parents=True, exist_ok=True)
else:
    temp_ctx = tempfile.TemporaryDirectory(prefix="vincent-opt-engine-", dir="/tmp")
    cache_path = Path(temp_ctx.name)
    os.chmod(cache_path, 0o700)

try:
    native_exec_cfg = NativeExecutionConfig(
        steps=int(_get_param("VINCENT_NATIVE_STEPS", "8")),
        batch_size=int(_get_param("VINCENT_NATIVE_BATCH_SIZE", "2")),
        seq_len=int(_get_param("VINCENT_NATIVE_SEQ_LEN", "64")),
        eval_batches=int(_get_param("VINCENT_NATIVE_EVAL_BATCHES", "2")),
        lr=float(_get_param("VINCENT_NATIVE_LR", "1e-4")),
        retention_every=int(_get_param("VINCENT_RETENTION_EVERY", "3")),
        retention_weight=float(_get_param("VINCENT_RETENTION_WEIGHT", "0.5")),
        cpu_threads=4,
        artifact_cache_dir=str(cache_path / "compiled_artifacts"),
    )
    method_runner, stack_runner = build_default_native_runners(native_exec_cfg)

    cfg = EngineConfig(
        cache_dir=str(cache_path),
        source_digest=SOURCE_DIGEST,
        seed=SEED,
        stages=[s.strip().upper() for s in STAGES.split(",") if s.strip()],
        native_checkpoint_dir=ckpt_dir_arg,
        resume=True,
        confirmation_seeds=CONFIRMATION_SEEDS,
        retention_eps=RETENTION_EPS,
        require_native_deps=True,
    )
    engine = UnifiedOptimizationEngine(cfg, method_runner=method_runner, stack_runner=stack_runner)
    result = engine.run()

    post_verify = verify_checkpoint_inventory(ckpt_dir_arg) if ckpt_dir_arg else {"ok": False, "reason": "CHECKPOINT_DIR_MISSING"}
    parent_unchanged = (
        bool(pre_verify.get("ok") and post_verify.get("ok") and pre_verify.get("inventory_fingerprint") == post_verify.get("inventory_fingerprint"))
        if ckpt_dir_arg
        else None
    )

    audit = build_source_coverage_audit()
    compat = build_compatibility_matrix(registry)
    report_md = render_markdown_report(registry, audit, compat, result)
    report_path = cache_path / "REPORT.md"
    report_path.write_text(report_md, encoding="utf-8")

    stage_c = result["stage_results"].get("C", {})
    stage_f = result["stage_results"].get("F", {})
    summary = {
        "status": f"{notebook_name}_COMPLETE" if parent_unchanged is not False else f"{notebook_name}_HOLD_CHECKPOINT_MUTATED",
        "execution_device": "cpu",
        "actual_model": bool(stage_c.get("actual_model") or stage_f.get("actual_model")),
        "parent_unchanged": parent_unchanged,
        "promotion_allowed": False,
        "quality_claim_allowed": False,
        "dependencies": deps,
        "checkpoint_verified_pre": bool(pre_verify.get("ok")),
        "checkpoint_verified_post": bool(post_verify.get("ok")),
        "checkpoint_manifest_sha256": pre_verify.get("manifest_sha256"),
        "completed_stages": result["completed_stages"],
        "cache_entries": result["cache_entries"],
        "confirmation_seeds": CONFIRMATION_SEEDS,
        "stage_c_status": stage_c.get("status"),
        "stage_f_status": stage_f.get("status"),
        "stage_e_promoted": [
            s["stack_id"] for s in result["stage_results"].get("E", {}).get("promoted_to_stage_f", [])
        ],
        "report_path": str(report_path),
        "elapsed_s": round(time.monotonic() - start_monotonic, 3),
        "peak_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024,
    }
    _exit_notebook(summary)
finally:
    if temp_ctx is not None:
        temp_ctx.cleanup()
