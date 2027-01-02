# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 09 - serve Vincent-1 (OpenAI-compatible)
# MAGIC Starts vLLM on the GPU node and the Vincent API in front of it (auth, versioning, reasoning_effort, streaming). Once running, Vincent needs no external proprietary API.
# MAGIC
# MAGIC **Safety defaults:** `DRY_RUN=true` (plans + estimates only: no downloads, no GPU training, no paid API calls).
# MAGIC Set `DRY_RUN=false` only after you have authorised the spend.

# COMMAND ----------

# MAGIC %pip install -q -r ../requirements-gpu.txt

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import sys, json
from pathlib import Path
sys.path.insert(0, str(Path.cwd().parent))          # repo root when the notebook lives in <repo>/notebooks
from vincent import nb
ROOT = nb.setup()
DRY_RUN = nb.flag("DRY_RUN", "true")
print("repo:", ROOT, "| DRY_RUN:", DRY_RUN)

# COMMAND ----------

MODEL_PATH = nb.widget("MODEL_PATH", "/Volumes/main/vincent/models/vincent-1-v1")
cmd_vllm = f"python -m vllm.entrypoints.openai.api_server --model {MODEL_PATH} --served-model-name vincent --dtype bfloat16 --max-model-len 8192 --gpu-memory-utilization 0.90 --port 8000"
cmd_api = "VINCENT_MODELS_FILE=models.yaml uvicorn vincent.serve.app:app_from_env --factory --host 0.0.0.0 --port 8080"
print(cmd_vllm); print(cmd_api)
if not DRY_RUN:
    import subprocess, os
    assert os.environ.get("VINCENT_API_KEY"), "set VINCENT_API_KEY (secret scope) before serving"
    subprocess.Popen(cmd_vllm.split()); subprocess.Popen(cmd_api, shell=True, cwd=ROOT)
