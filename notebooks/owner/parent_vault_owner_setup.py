# Databricks notebook source
# OWNER ONLY. Run this yourself in the Databricks workspace (Serverless, free), signed in as you. Do not run it as a job or as the service principal.
# It copies the pinned parent files into a new volume that you own, verifies every copy, and gives the training identity READ VOLUME only.
# The originals are only read. Re running it is safe: existing copies are verified, never overwritten.

# COMMAND ----------

import hashlib,json,os,shutil

SRC="/Volumes/workspace/default/vincent_checkpoints"
DST="/Volumes/workspace/default/vincent_parent_readonly"
VOLUME="workspace.default.vincent_parent_readonly"
TRAINER="25bdd244-46f5-4d44-a661-d040d7624235"
PARENT="native_sampled_recovery_v9b/"
INPUTS="native_unification_inputs_v2/"
MANIFEST="bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"

who=spark.sql("SELECT current_user() AS u").collect()[0]["u"]
assert who!=TRAINER and "@" in who, "run this as yourself, not as the service principal"
spark.sql(f"CREATE VOLUME IF NOT EXISTS {VOLUME} COMMENT 'Read only copy of the pinned Vincent parent. The training identity has READ VOLUME only.'")

# COMMAND ----------

def sha(path):
    with open(path,"rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()

assert sha(f"{SRC}/{PARENT}provenance_manifest.json")==MANIFEST, "unexpected parent manifest"
with open(f"{SRC}/{PARENT}provenance_manifest.json") as handle:
    shards=list(json.load(handle)["shard_sha256"])
names=[PARENT+n for n in shards+["config.json","tokenizer.json","model.safetensors.index.json","provenance_manifest.json","VINCent_COMPLETE.json"]]
names+=[INPUTS+n for n in ["corpus/reference-structured-clean.jsonl","validation/data/quant/corpus_v1/validation.jsonl",
                           "validation/data/quant/real_v2/validation.jsonl","corpus/receipt.json"]]
assert len(names)==16, f"expected 16 files, found {len(names)}"
for name in names:
    source,target=f"{SRC}/{name}",f"{DST}/{name}"
    os.makedirs(os.path.dirname(target),exist_ok=True)
    if not os.path.exists(target):
        shutil.copyfile(source,target)
    assert sha(target)==sha(source), f"copy differs: {name}"
print("verified copies:",len(names))

# COMMAND ----------

spark.sql(f"GRANT READ VOLUME ON VOLUME {VOLUME} TO `{TRAINER}`")
grants=spark.sql(f"SHOW GRANTS `{TRAINER}` ON VOLUME {VOLUME}")
display(grants)
held={row["ActionType"].upper().replace("_"," ") for row in grants.collect()}
assert "READ VOLUME" in held and not held&{"WRITE VOLUME","ALL PRIVILEGES","MANAGE"}, f"training identity holds {sorted(held)}"
print("OK: the training identity can read the parent copy and has no write grant on it")
