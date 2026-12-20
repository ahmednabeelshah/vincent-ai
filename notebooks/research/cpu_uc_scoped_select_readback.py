# Databricks notebook source
"""UC permission readback after an owner-scoped SELECT grant; no mutations."""
import json
from pathlib import Path

TABLE = "workspace.default.vincent_candidate_root_registry"
VOLUME = "/Volumes/workspace/default/vincent_research_state"
FIELDS = [("campaign","string",False),("root_sha","string",True),
          ("fence","bigint",False),("owner_run","string",False),
          ("revision","bigint",False),("remaining_bytes","bigint",False),
          ("pending_ticket","string",True),("expires_at","timestamp",False)]

# Each probe is independent. Do not expose row contents, principal IDs,
# volume files, exception messages, storage locations, or credentials.
flags = {"ID":False,"READ":False,"SCHEMA":False,"ISO":False,"DELTA":False,
         "EMPTY":False,"VOL":False}
errors = {}
def probe(key, fn):
    try:
        flags[key] = fn() is True
    except Exception as exc:
        errors[key] = type(exc).__name__

def identity():
    rows = spark.sql("SELECT current_user()").collect()
    return len(rows) == 1 and bool(rows[0][0])

def count():
    rows = spark.sql(f"SELECT COUNT(*) FROM {TABLE}").collect()
    if len(rows) != 1 or type(rows[0][0]) is not int:
        raise ValueError("UNEXPECTED_COUNT")
    flags["EMPTY"] = rows[0][0] == 0
    return True

def schema():
    rows = spark.sql("""SELECT column_name, data_type, is_nullable
        FROM workspace.information_schema.columns
        WHERE table_schema = 'default'
        AND table_name = 'vincent_candidate_root_registry'
        ORDER BY ordinal_position""").collect()
    cols=[]
    for row in rows:
        kind=str(row[1]).lower().strip()
        nullable=str(row[2]).upper().strip()
        if nullable not in ("YES","NO"):
            raise ValueError("UNKNOWN_NULLABILITY")
        cols.append((str(row[0]), {"long":"bigint"}.get(kind,kind), nullable=="YES"))
    return cols == FIELDS

def detail():
    rows=spark.sql(f"DESCRIBE DETAIL {TABLE}").collect()
    if len(rows)!=1:
        raise ValueError("AMBIGUOUS_DETAIL")
    row=rows[0].asDict()
    flags["DELTA"] = str(row.get("format","")).lower()=="delta"
    props=row.get("properties")
    return isinstance(props,dict) and props.get("delta.isolationLevel")=="Serializable"

probe("ID",identity)
probe("READ",count)
probe("SCHEMA",schema)
probe("ISO",detail)
probe("VOL",lambda: Path(VOLUME).is_dir())
status="UC_SELECT_READBACK_HOLD_CUSTODY_"+"_".join(k+str(int(v)) for k,v in flags.items())
report={"status":status,"execution_device":"cpu","actual_model":False,
        "training_started":False,"optimizer_steps":0,"candidate_writes":0,
        "free_capacity_verified":False,"provider_fence_verified":False,
        "promotion_allowed":False,"quality_claim_allowed":False,
        "quality_gate":{"status":status,"metrics":{**flags,"errors":errors}}}
dbutils.notebook.exit(json.dumps(report,sort_keys=True,allow_nan=False))
