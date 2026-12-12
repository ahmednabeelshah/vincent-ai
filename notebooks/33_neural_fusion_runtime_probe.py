# Databricks notebook source
# Read-only diagnostics. Execute only after independent zero-cost verification.
# No installs, weights, training, storage writes or model code execution.
import json
import os
import shutil
import urllib.request
from pathlib import Path

ROOT = Path("/Volumes/workspace/default/vincent_checkpoints/neural_fusion")
URL = "https://huggingface.co/api/models/zai-org/GLM-5/revision/c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2"

def probe():
    result = {"status": "RUNTIME_DIAGNOSTICS", "credit_coverage_verified": False,
              "shared_cpu_gpu_storage_verified": False, "model_execution_performed": False}
    try:
        with urllib.request.urlopen(URL, timeout=15) as response:
            payload = response.read(1024 * 1024 + 1)
            if len(payload) > 1024 * 1024:
                raise ValueError("metadata too large")
            metadata = json.loads(payload)
            result["databricks_hf_egress"] = metadata.get("sha") == "c183ef8c61faee82855eca1ed9bb3a9a7ce3b0b2"
    except Exception as exc:
        result.update(databricks_hf_egress=False, hf_error=type(exc).__name__)
    result["volume_visible"] = ROOT.is_dir()
    try:
        result["scratch_free_bytes"] = shutil.disk_usage("/local_disk0").free
    except OSError:
        result["scratch_free_bytes"] = None
    # statvfs on object storage may be synthetic; do not treat as a quota.
    result["volume_capacity_verified"] = False
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["gpus"] = [{"name": torch.cuda.get_device_name(i),
                           "total_bytes": torch.cuda.get_device_properties(i).total_memory}
                          for i in range(torch.cuda.device_count())]
    except Exception as exc:
        result.update(cuda_available=False, gpu_error=type(exc).__name__)
    return result

report = probe()
print(json.dumps(report, sort_keys=True))
dbutils.notebook.exit(json.dumps(report, sort_keys=True))
