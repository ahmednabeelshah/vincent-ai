# --- Paste as first cell / replace existing principal+path guard in every
# notebooks/research/cpu_native_opt_* notebook (OPT-001..005) ---
import os, sys
sys.path.insert(0, os.getcwd())
from vincent.databricks_guard import guard_and_resolve

try:
    _principal = spark.sql("SELECT current_user()").first()[0]  # noqa: F821
except Exception:
    _principal = os.environ.get("DATABRICKS_PRINCIPAL", "")

# Optional widgets/env: VINCENT_PARENT_PATH, VINCENT_CANDIDATE_PATH
_paths = guard_and_resolve(_principal)
PARENT = _paths["parent"]          # replaces /Volumes/workspace/default/vincent_parent_readonly/...
CANDIDATE = _paths["candidate"]    # replaces /Volumes/workspace/default/vincent_checkpoint_sync/...
print({"principal": _principal, **_paths})
# Fail-safe: unauthorized principal or missing shared/legacy volume raises
# before any training; parent data is read-only, never written.
