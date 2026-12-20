# Databricks notebook source
"""Read-only UC registry readiness, no training or mutation."""
import json
from pathlib import Path
TABLE = "workspace.default.vincent_candidate_root_registry"
VOLUME = "/Volumes/workspace/default/vincent_research_state"
FIELDS = [("campaign","string",False),("root_sha","string",True),
          ("fence","bigint",False),("owner_run","string",False),
          ("revision","bigint",False),("remaining_bytes","bigint",False),
          ("pending_ticket","string",True),("expires_at","timestamp",False)]
report = {"actual_model":False,"training_started":False,"optimizer_steps":0,
          "candidate_writes":0,"quality_claim_allowed":False,"promotion_allowed":False,
          "free_capacity_verified":False,"provider_fence_verified":False}
stage = "SCHEMA"
try:
    cols = [(f.name,f.dataType.simpleString(),f.nullable) for f in spark.table(TABLE).schema.fields]
    report["schema_columns"] = cols
    report["schema_matches"] = cols == FIELDS
    stage = "ISOLATION"
    props = [x.asDict() for x in spark.sql(
        f"SHOW TBLPROPERTIES {TABLE} ('delta.isolationLevel')").collect()]
    report["serializable"] = len(props)==1 and props[0].get("value")=="Serializable"
    stage = "FORMAT"
    detail = spark.sql(f"DESCRIBE DETAIL {TABLE}").collect()[0].asDict()
    report["delta_format"] = str(detail.get("format","")).lower()=="delta"
    stage = "REGISTRY_COUNT"
    report["registry_row_count"] = spark.table(TABLE).count()
    report["registry_empty"] = report["registry_row_count"]==0
    stage = "ACCESS"
    report["volume_visible"] = Path(VOLUME).is_dir()
    for key,sql in (("table","SHOW GRANTS ON TABLE "+TABLE),
                    ("volume","SHOW GRANTS ON VOLUME workspace.default.vincent_research_state")):
        try:
            rows = spark.sql(sql).collect()
            report[key+"_grant_query_succeeded"] = True
            report[key+"_grant_rows"] = len(rows)
        except Exception as e:
            report[key+"_grant_query_succeeded"] = False
            report[key+"_grant_error_type"] = type(e).__name__
    report["schema_and_isolation_verified"] = all(report[k] for k in
        ("schema_matches","serializable","delta_format"))
    status = ("UC_REGISTRY_READINESS_HOLD_CUSTODY" if report["schema_and_isolation_verified"]
              else "UC_REGISTRY_READINESS_HOLD_SCHEMA")
except Exception as exc:
    report["error_type"] = type(exc).__name__
    status = "UC_REGISTRY_READINESS_HOLD_"+stage
report["status"] = status
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "promotion_allowed":False,"quality_claim_allowed":False,
    "quality_gate":{"status":status,"metrics":report}},sort_keys=True,allow_nan=False))
