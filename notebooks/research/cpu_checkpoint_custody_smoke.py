# Databricks notebook source
"""Private storage smoke: synthetic bytes only, no model or dataset read."""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

stage="ADMISSION"
start=time.monotonic()
metrics={"promotable":False,"optimizer_steps":0,"actual_checkpoint_transferred":False}
try:
    if os.environ.get("GITHUB_ACTIONS")=="true":
        raise RuntimeError("private scope")
    root=next(p for p in (Path.cwd(),*Path.cwd().parents)
              if (p/"bridge/checkpoint_custody.py").is_file())
    sys.path.insert(0,str(root))
    from bridge import checkpoint_custody as c
    store=c.VolumeStore(c.SMOKE_VOLUME,smoke=True)
    stage="FIXTURE"
    with tempfile.TemporaryDirectory(prefix="vincent-custody-smoke-") as tmp:
        folder=Path(tmp)/"source"
        folder.mkdir(mode=0o700)
        part=folder/"part-0000.safetensors"
        part.write_bytes(b"Vincent synthetic storage smoke fixture; not model data.")
        f=c.file_spec(part)
        (folder/"manifest.json").write_bytes(c.encoded(dict(step=1,files={f["name"]:[f["size"],f["sha256"]]})))
        (folder/"COMPLETE").write_text(c.file_spec(folder/"manifest.json")["sha256"])
        doc=c.journal_manifest(folder,"7f3dbda382ec303ddd0e0453134f96e70b2fa221")
        i=c.validate(doc)
        stage="PUBLISH"
        # Seed one verified part only, exercising resume without replacing it.
        store.mkdir(i)
        if not store.exists(i,f["name"]):
            with part.open("rb") as stream:
                store.write(i,f["name"],stream)
        before=store.path(i,f["name"]).stat().st_mtime_ns
        metrics["published"]=c.publish(store,folder,doc)==i
        metrics["resume_preserved"]=before==store.path(i,f["name"]).stat().st_mtime_ns
        stage="READBACK"
        metrics["verified"]=c.verify(store,i)==doc
        metrics["repeat_idempotent"]=c.publish(store,folder,doc)==i
        stage="RESTORE"
        out=Path(tmp)/"restored"
        metrics["restored"]=c.restore(store,i,out)==doc
        metrics["journal_members_exact"]=set(p.name for p in out.iterdir())=={x["name"] for x in doc["files"]}
        metrics["restored_lineage_exact"]=c.journal_manifest(out,doc["source"])==doc
        metrics["bytes_verified"]=sum(x["size"] for x in doc["files"])
        if not all(metrics[k] is True for k in ("published","resume_preserved","verified","repeat_idempotent","restored","journal_members_exact","restored_lineage_exact")):
            raise ValueError("storage smoke mismatch")
    status="PRIVATE_CHECKPOINT_CUSTODY_SMOKE_COMPLETE"
except Exception as e:
    status="PRIVATE_CHECKPOINT_CUSTODY_SMOKE_FAILED_"+stage+"_"+type(e).__name__
metrics["elapsed_seconds"]=time.monotonic()-start
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu","quality_claim_allowed":False,
    "promotion_allowed":False,"quality_gate":{"status":status,"result":metrics}},sort_keys=True))
