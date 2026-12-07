# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 08 - evaluation lab, regression gate, promotion
# MAGIC Runs the synthetic suites (and any local benchmark jsonl you register) against a model served by the Vincent API / vLLM, compares to the baseline run, gates promotion.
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

from vincent.evalab import build_suite, run_eval, regression_gate
from vincent.evalab.mocks import NoisyOracle
from vincent.serve.backends import UpstreamBackend
from vincent.evalab.runner import Generation
tasks = build_suite(int(nb.widget("N_PER_DOMAIN", "50")), split="heldout")
class Served:
    def __init__(self, base, model, key=""): self.b, self.name = UpstreamBackend(base, model, key), model
    def generate(self, t):
        import time; t0 = time.time(); r = self.b.generate([{"role":"user","content":t.prompt}], 512, 0.0)
        return Generation(r["text"], r["prompt_tokens"], r["completion_tokens"], time.time() - t0)
model = NoisyOracle(0.5) if DRY_RUN else Served(nb.widget("ENDPOINT", "http://127.0.0.1:8000/v1"), nb.widget("SERVED_MODEL", "vincent"))
res = run_eval(model, tasks, ROOT / "runs/eval_candidate.jsonl")
print({k: res[k] for k in ("model", "n", "overall_acc", "macro_acc", "latency_p50_s", "tokens_per_correct")}); print({d: round(v["acc"], 3) for d, v in res["domains"].items()})
