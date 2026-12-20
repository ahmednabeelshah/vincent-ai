# Databricks notebook source
"""Read-only capacity/ACL evidence on the existing private research volume."""
import json
import os
from pathlib import Path

VOLUME = "workspace.default.vincent_research_state"
PATH = Path("/Volumes/workspace/default/vincent_research_state")
report = {"actual_model":False,"training_started":False,"optimizer_steps":0,
          "candidate_writes":0,"promotion_allowed":False,"quality_claim_allowed":False,
          "free_capacity_verified":False,"provider_fence_verified":False,
          "full_acl_verified":False}
flags = {"MANAGED":False,"GRANTS":False,"RR":False,"RW":False,"EXTRAW":False,
         "SCAN":False}
errors = {}
try:
    rows = spark.sql(f"DESCRIBE VOLUME {VOLUME}").collect()
    if len(rows) != 1:
        raise ValueError("UNEXPECTED_VOLUME_CARDINALITY")
    row = rows[0].asDict()
    flags["MANAGED"] = str(row.get("volumeType","")).upper()=="MANAGED"
except Exception as exc:
    errors["volume"] = type(exc).__name__
try:
    principal = str(spark.sql("SELECT current_user()").collect()[0][0]).casefold()
    rows = spark.sql(f"SHOW GRANTS ON VOLUME {VOLUME}").collect()
    grants = [{str(k).casefold():v for k,v in row.asDict().items()} for row in rows]
    if any(not isinstance(g.get("principal"),str) or not isinstance(g.get("actiontype"),str) for g in grants):
        raise ValueError("UNKNOWN_GRANT_SCHEMA")
    flags["GRANTS"] = True
    for g in grants:
        action = g["actiontype"].upper().replace("_"," ")
        same = g["principal"].casefold()==principal
        if same:
            flags["RR"] |= action in ("READ VOLUME","ALL PRIVILEGES")
            flags["RW"] |= action in ("WRITE VOLUME","ALL PRIVILEGES")
        elif action in ("WRITE VOLUME","ALL PRIVILEGES","MANAGE"):
            flags["EXTRAW"] = True
    report["visible_grant_count"] = len(grants)
except Exception as exc:
    errors["grants"] = type(exc).__name__
# Metadata only, no filenames or content in output. Bound enumeration, and
# never interpret local statvfs/FUSE figures or visible used bytes as quota.
try:
    pending=[PATH]
    entries=0
    visible_bytes=0
    complete=True
    while pending and complete:
        folder=pending.pop()
        with os.scandir(folder) as it:
            for item in it:
                entries += 1
                if entries > 1024:
                    complete=False
                    break
                if item.is_symlink():
                    complete=False
                    break
                if item.is_dir(follow_symlinks=False):
                    pending.append(Path(item.path))
                elif item.is_file(follow_symlinks=False):
                    visible_bytes += item.stat(follow_symlinks=False).st_size
                else:
                    complete=False
                    break
    flags["SCAN"]=complete
    report["visible_entries"]=entries
    report["visible_bytes"]=visible_bytes
except Exception as exc:
    errors["scan"]=type(exc).__name__
report.update(flags)
report["errors"]=errors
# EXTRAW0 only means no unrelated writer in this caller's visible grant set.
# It does not certify inherited ACL completeness or independent provider capacity.
status="UC_VOLUME_HOLD_CAPACITY_FENCE_"+"_".join(k+str(int(v)) for k,v in flags.items())
report["status"]=status
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "promotion_allowed":False,"quality_claim_allowed":False,
    "quality_gate":{"status":status,"metrics":report}},sort_keys=True,allow_nan=False))
