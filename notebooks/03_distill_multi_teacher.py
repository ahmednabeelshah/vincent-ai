# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 03 - multi-teacher distillation data
# MAGIC Parallel frozen API teachers (license-gated) -> cross-verification (verifier, else teacher consensus) -> distillation set. Token-level KD is available when teachers are local models (`vincent.training.distill.kd_loss_fn`).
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

from vincent.training import distill
from vincent import licensing
TEACHERS = ["openai/gpt-oss-120b", "Qwen/Qwen3-30B-A3B"]       # must exist in licenses.yaml with output_distillation: allowed
print([licensing.check_teacher(t, strict=True) for t in TEACHERS])

# COMMAND ----------

prompts = [json.loads(l)["prompt"] for l in open(nb.widget("PROMPTS", str(ROOT / "runs/data/accepted.jsonl")))][:int(nb.widget("N_PROMPTS", "200"))] if not DRY_RUN else ["demo prompt"]
if DRY_RUN:
    teachers = [distill.APITeacher("tiny-local-test", lambda p: "stub-answer")]*2     # mock teachers, no network
else:
    import os, urllib.request
    def make_teacher(model_id, endpoint):
        def call(p):  # Databricks Foundation Model API (paid): reads token from the environment, never logged
            req = urllib.request.Request(f"{os.environ['DATABRICKS_HOST']}/serving-endpoints/{endpoint}/invocations",
                  json.dumps({"messages":[{"role":"user","content":p}],"max_tokens":1024}).encode(),
                  {"Authorization": "Bearer " + os.environ["DATABRICKS_TOKEN"], "Content-Type": "application/json"})
            return json.loads(urllib.request.urlopen(req, timeout=120).read())["choices"][0]["message"]["content"]
        return distill.APITeacher(model_id, call)
    teachers = [make_teacher("openai/gpt-oss-120b", "databricks-gpt-oss-120b"), make_teacher("Qwen/Qwen3-30B-A3B", "databricks-qwen3-next-80b-a3b-instruct")]
out = distill.collect_api_data(teachers, prompts, min_agree=2, strict_license=not DRY_RUN)
print(out["stats"], "calls:", out["calls"])
