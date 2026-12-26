# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent AI - Unified Hardware Optimization Engine (CPU Research Notebook v1)
# MAGIC
# MAGIC Resumable Databricks CPU execution route for Stages A through G.
# MAGIC - Strict INR 0 policy: CPU-only, zero GPU, zero paid APIs, zero checkpoint mutation.
# MAGIC - Preserves immutable V9B parent (`617,426,443` semantic coefficients, `27` banks, `56` blocks).
# MAGIC - Uses read-only Unity Catalog Volume path for `VINCent_COMPLETE.json` verification.

# COMMAND ----------

import json
import os
import sys
from pathlib import Path

# COMMAND ----------

# Configuration widgets (safe defaults; override via Databricks job parameters)
def _get_param(name: str, default: str) -> str:
    try:
        return dbutils.widgets.get(name)  # type: ignore[name-defined]
    except Exception:
        return os.environ.get(name, default)

REPO_ROOT = Path(_get_param("VINCENT_REPO_ROOT", str(Path.cwd())))
CHECKPOINT_DIR = _get_param(
    "VINCENT_READONLY_CHECKPOINT_DIR",
    "/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b",
)
CACHE_DIR = _get_param("VINCENT_OPT_CACHE_DIR", "/tmp/vincent_opt_engine_cache")
STAGES = _get_param("VINCENT_OPT_STAGES", "A,B,C,D,E,F,G")
SOURCE_DIGEST = _get_param("VINCENT_SOURCE_DIGEST", "research/unified-hardware-optimization-engine-20261226")
SEED = int(_get_param("VINCENT_OPT_SEED", "0"))

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# COMMAND ----------

from vincent.optimization_engine import (
    EngineConfig,
    UnifiedOptimizationEngine,
    build_compatibility_matrix,
    build_master_registry,
    build_source_coverage_audit,
    render_markdown_report,
    validate_registry,
)

registry = build_master_registry()
errors = validate_registry(registry)
assert not errors, f"Registry validation failed: {errors}"

cfg = EngineConfig(
    cache_dir=CACHE_DIR,
    source_digest=SOURCE_DIGEST,
    seed=SEED,
    stages=[s.strip().upper() for s in STAGES.split(",") if s.strip()],
    native_checkpoint_dir=CHECKPOINT_DIR if Path(CHECKPOINT_DIR).exists() else None,
    resume=True,
)
engine = UnifiedOptimizationEngine(cfg)
result = engine.run()

print(json.dumps({
    "completed_stages": result["completed_stages"],
    "cache_entries": result["cache_entries"],
    "hardware_profile": result["hardware_profile"],
    "stage_c_status": result["stage_results"].get("C", {}).get("status"),
    "stage_e_promoted": [
        s["stack_id"] for s in result["stage_results"].get("E", {}).get("promoted_to_stage_f", [])
    ],
}, indent=2))

# COMMAND ----------

# Render concise Markdown receipt for independent acceptance verification
audit = build_source_coverage_audit()
compat = build_compatibility_matrix(registry)
report_md = render_markdown_report(registry, audit, compat, result)
report_path = Path(CACHE_DIR) / "REPORT.md"
report_path.parent.mkdir(parents=True, exist_ok=True)
report_path.write_text(report_md, encoding="utf-8")
print(f"Wrote report to {report_path}")
