# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent Neural Fusion — authorized pilot
# MAGIC CPU only. One publisher checkpoint, pinned revision, 10 GB payload ceiling.
# MAGIC Run only in the secondary workspace after confirming storage/credit coverage.
# COMMAND ----------
# MAGIC %pip install huggingface_hub
# COMMAND ----------
import json, hashlib, re, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, hf_hub_download
dbutils.widgets.text("CONFIRM", "")
dbutils.widgets.text("FILE_WORKERS", "8")
if dbutils.widgets.get("CONFIRM") != "I-AUTHORIZE-CHECKPOINT-DOWNLOAD":
    raise ValueError("Confirm CPU/storage credit coverage and set CONFIRM")
root = Path("/Volumes/workspace/default/vincent_checkpoints/neural_fusion")
if not root.is_dir():
    raise ValueError("Existing authorized checkpoint volume required")
repo = "mistralai/Ministral-3-3B-Instruct-2512"
revision = "d07744a1b69c36ce86636d90ac03c7ca710d40d4"
model_id = "mistral.ministral-3-3b-instruct"
info = HfApi().model_info(repo, revision=revision, files_metadata=True)
if info.sha != revision or info.gated or getattr(info.card_data, "license", None) != "apache-2.0":
    raise ValueError("Checkpoint identity/access/license preflight failed")
def allowed(s):
    p = Path(s.rfilename)
    return not p.is_absolute() and ".." not in p.parts and (p.suffix in {".safetensors",".json",".txt",".model",".tiktoken",".jinja"} or p.name in {"LICENSE","NOTICE","README.md"})
files = [s for s in info.siblings if allowed(s)]
if not any(s.rfilename.endswith(".safetensors") for s in files) or not any(s.rfilename in {"config.json","params.json"} for s in files):
    raise ValueError("Missing checkpoint files")
if any(type(s.size) is not int or s.size < 0 for s in files):
    raise ValueError("Unknown file size")
total = sum(s.size for s in files)
if total > 10_000_000_000:
    raise ValueError("10 GB payload ceiling exceeded")
dest = root / model_id / revision
dest.mkdir(parents=True, exist_ok=True)
workers = max(1,min(8,int(dbutils.widgets.get("FILE_WORKERS"))))
start = time.monotonic()
def transfer(s):
    p = Path(hf_hub_download(repo, filename=s.rfilename, revision=revision, local_dir=dest))
    if p.stat().st_size != s.size:
        raise ValueError("Size mismatch: "+s.rfilename)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(8*1024*1024),b""):
            h.update(b)
    digest = h.hexdigest()
    expected = getattr(getattr(s,"lfs",None),"sha256",None)
    if expected and digest != expected:
        raise ValueError("Publisher checksum mismatch: "+s.rfilename)
    return {"path":s.rfilename,"bytes":s.size,"sha256":digest,"publisher_sha256_checked":bool(expected)}
with ThreadPoolExecutor(max_workers=workers) as pool:
    receipts = list(pool.map(transfer, files))
report = {"id":model_id,"repo":repo,"revision":revision,"license":"apache-2.0","status":"downloaded_file_verified_not_model_validated","bytes":total,"files":receipts,"elapsed_seconds":round(time.monotonic()-start,2),"neural_fusion_completed":False}
(dest/"vincent_acquisition_receipt.json").write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
