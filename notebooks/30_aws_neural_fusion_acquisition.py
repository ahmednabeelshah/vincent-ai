# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent: 34-model checkpoint acquisition (CPU only)
# MAGIC Run in the secondary workspace on a CPU environment, from this Git branch.
# MAGIC Default is metadata-only. No model weights are transferred until a reviewed
# MAGIC plan, volume, cumulative storage ceiling and explicit confirmation are provided.
# MAGIC CPU, storage, network and retention may consume credits. No GPU needed.

# COMMAND ----------

# MAGIC %pip install huggingface_hub

# COMMAND ----------

import json
import os
import sys
from pathlib import Path

dbutils.widgets.text("REPO_ROOT", "")
dbutils.widgets.text("MODE", "inventory")
dbutils.widgets.text("STORE", "")
dbutils.widgets.text("PLAN_FILE", "")
dbutils.widgets.text("MAX_TOTAL_BYTES", "0")
dbutils.widgets.text("CONFIRM", "")

root_text = dbutils.widgets.get("REPO_ROOT").strip()
if root_text:
    root = Path(root_text).resolve()
else:
    root = next((p for p in [Path.cwd(), *Path.cwd().parents]
                 if (p / "vincent/neural_fusion/manifest.json").is_file()), None)
if root is None or not (root / "vincent/neural_fusion/manifest.json").is_file():
    raise ValueError("Set REPO_ROOT to the Vincent Git folder on dev/aws-neural-fusion")
sys.path.insert(0, str(root))

from huggingface_hub import HfApi
from vincent.neural_fusion.prepare import inventory, allowed_file, validate_plan, acquire

models = inventory()
assert len(models) == 34 and len({m["id"] for m in models}) == 34
mode = dbutils.widgets.get("MODE")
if mode not in {"inventory", "download"}:
    raise ValueError("MODE must be inventory or download")
api = HfApi()

# COMMAND ----------

# Resolve candidate sources and sizes without downloading weights.
# HF access token, if necessary, must already be configured privately.
def metadata(repo, revision=None):
    if not repo:
        raise ValueError("Missing source")
    info = api.model_info(repo, revision=revision, files_metadata=True)
    files = [s for s in info.siblings if allowed_file(s.rfilename)]
    if not any(s.rfilename.endswith(".safetensors") for s in files):
        raise ValueError("No eligible safetensors")
    if not any(s.rfilename == "config.json" for s in files):
        raise ValueError("No config.json")
    if any(type(s.size) is not int or s.size < 0 for s in files):
        raise ValueError("Unknown file size")
    card = getattr(info, "card_data", None)
    return {"repo": repo, "revision": info.sha,
            "gated": info.gated, "license_metadata": getattr(card, "license", None),
            "bytes": sum(s.size for s in files),
            "files": len(files)}

if mode == "inventory":
    rows = []
    for m in models:
        try:
            rows.append({"id": m["id"], **metadata(m["source_hint"]),
                         "status": "metadata_only_not_approved"})
        except Exception as exc:
            rows.append({"id": m["id"], "status": "unresolved",
                         "error_type": type(exc).__name__})
    print(json.dumps({"models": rows, "resolved": sum("bytes" in r for r in rows),
                      "known_bytes": sum(r.get("bytes", 0) for r in rows),
                      "weights_downloaded_this_run": 0}, indent=2))
else:
    if dbutils.widgets.get("CONFIRM") != "I-AUTHORIZE-CHECKPOINT-DOWNLOAD":
        raise ValueError("Explicit confirmation required")
    store = Path(dbutils.widgets.get("STORE"))
    if not store.is_absolute() or tuple(store.parts[:2]) != ("/", "Volumes") or len(store.parts) < 5:
        raise ValueError("Use an existing authorized Unity Catalog volume under /Volumes")
    if not store.is_dir():
        raise ValueError("Checkpoint directory must already exist")
    limit = int(dbutils.widgets.get("MAX_TOTAL_BYTES"))
    if limit <= 0:
        raise ValueError("Positive cumulative storage ceiling required")
    plans = json.loads(Path(dbutils.widgets.get("PLAN_FILE")).read_text())
    if not isinstance(plans, list) or len(plans) != 34 or {p["id"] for p in plans} != {m["id"] for m in models}:
        raise ValueError("Exactly one approved plan per registry model required")
    sizes = []
    for p in plans:
        validate_plan(p, models)
        actual = metadata(p["repo"], p["revision"])
        if actual["revision"] != p["revision"] or actual["bytes"] > p["max_bytes"]:
            raise ValueError("Pinned model or per-model storage budget mismatch")
        sizes.append(actual["bytes"])
    if sum(sizes) > limit:
        raise ValueError("Cumulative storage budget exceeded before downloads")
    print(json.dumps({"planned_bytes": sum(sizes), "models": len(plans)}))
    # Deliberately sequential to avoid saturating the workspace and duplicating storage.
    # Existing or partial paths stop safely; inspect receipts before any retry.
    for p in plans:
        dest = store / p["id"] / p["revision"]
        if dest.exists():
            raise ValueError("Existing checkpoint directory requires receipt review: " + p["id"])
    for p in plans:
        dest = acquire(p, store)
        print(json.dumps({"id": p["id"], "status": "downloaded_not_validated",
                          "receipt": str(dest / "vincent_acquisition_receipt.json")}))
