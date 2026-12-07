# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent 01 - verified dataset build
# MAGIC Streams synthetic verified data through dedupe -> decontamination -> objective verification -> quality scoring. Resumable: re-run to continue after an interruption.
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

from vincent.datafactory import synth, process, Decontaminator
from vincent.evalab import build_suite
N = int(nb.widget("N_EXAMPLES", "20000")); OUT = nb.widget("OUT_DIR", "/Volumes/main/vincent/data" if not DRY_RUN else str(ROOT / "runs" / "data"))
dc = Decontaminator(8); dc.add_tasks(build_suite(200, seed=1_000_003))          # eval prompts are never trained on
print("indexed eval n-grams:", len(dc.index))

# COMMAND ----------

stats = process(synth.generate(N, langs=["en","es","fr","de","pt","it","ur","ar","zh","hi"]), OUT, decon=dc, min_quality=0.8)
print(json.dumps(stats, indent=1)); print("accepted file:", Path(OUT) / "accepted.jsonl")

# COMMAND ----------

# OPTIONAL teacher expansion (paid API calls): disabled unless ALLOW_API_CALLS=true AND the license gate passes in strict mode.
if nb.flag("ALLOW_API_CALLS", "false"):
    from vincent.training.distill import APITeacher, collect_api_data
    raise SystemExit("wire your teacher callables here (see notebooks/03_distill)")
else:
    print("API teacher expansion skipped (ALLOW_API_CALLS=false)")
