# Databricks notebook source
"""Catalog-authoritative UC readiness; no writes or model compute."""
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
    rows = spark.sql("""SELECT column_name, data_type, is_nullable
        FROM workspace.information_schema.columns
        WHERE table_schema = 'default' AND table_name = 'vincent_candidate_root_registry'
        ORDER BY ordinal_position""").collect()
    def normalize_data_type(value):
        kind = str(value).lower().strip()
        return {"long":"bigint", "bigint":"bigint"}.get(kind,kind)
    def normalize_nullable(value):
        flag = str(value).upper().strip()
        if flag not in ("YES","NO"):
            raise ValueError("UNRECOGNIZED_CATALOG_NULLABILITY")
        return flag=="YES"
    cols = [(str(x[0]),normalize_data_type(x[1]),normalize_nullable(x[2])) for x in rows]
    report["schema_columns"] = cols
    report["schema_matches"] = cols == FIELDS
    report["names_types_match"] = [(x[0],x[1]) for x in cols] == [(x[0],x[1]) for x in FIELDS]
    report["nullability_match"] = [x[2] for x in cols] == [x[2] for x in FIELDS]
    stage = "DETAIL"
    details = spark.sql(f"DESCRIBE DETAIL {TABLE}").collect()
    if len(details) != 1:
        raise ValueError("UNEXPECTED_DETAIL_CARDINALITY")
    detail = details[0].asDict()
    report["delta_format"] = str(detail.get("format","")).lower()=="delta"
    properties = detail.get("properties")
    report["serializable"] = isinstance(properties,dict) and properties.get("delta.isolationLevel")=="Serializable"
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
    flags = ["COLS"+str(len(cols)), "TYPES"+str(int(report["names_types_match"])),
             "NULL"+str(int(report["nullability_match"])),
             "ISO"+str(int(report["serializable"])), "DELTA"+str(int(report["delta_format"])),
             "EMPTY"+str(int(report["registry_empty"])), "VOL"+str(int(report["volume_visible"])),
             "TG"+str(int(report["table_grant_query_succeeded"])),
             "VG"+str(int(report["volume_grant_query_succeeded"]))]
    status = "UC_CATALOG_HOLD_CUSTODY_" + "_".join(flags)
except Exception as exc:
    report["error_type"] = type(exc).__name__
    status = "UC_REGISTRY_READINESS_HOLD_"+stage+"_"+type(exc).__name__+"_COLS"+str(len(report.get("schema_columns",[])))+"_SCHEMA"+str(int(report.get("schema_matches",False)))
report["status"] = status
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu",
    "promotion_allowed":False,"quality_claim_allowed":False,
    "quality_gate":{"status":status,"metrics":report}},sort_keys=True,allow_nan=False))
