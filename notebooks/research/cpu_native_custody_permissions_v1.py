# Databricks notebook source
# Custody hardening probe (free CPU): which identity runs research jobs, what it may do on the checkpoint volumes, and create the candidate volume if allowed.
# Reads grants. The only change it can make is CREATE VOLUME IF NOT EXISTS for the dedicated candidate volume. Writes no file, loads no model.

# COMMAND ----------

import json,os,time
RUNNER="25bdd244-46f5-4d44-a661-d040d7624235"
CAT,SCH="workspace","default"
PARENT_VOL,CAND_VOL="vincent_checkpoints","vincent_candidates"
WANT={"READ VOLUME":"read","WRITE VOLUME":"write","ALL PRIVILEGES":"all","MANAGE":"manage","CREATE VOLUME":"mkvolume","CREATE SCHEMA":"mkschema",
      "USE SCHEMA":"useschema","USE CATALOG":"usecatalog"}
start=time.monotonic()
m={"optimizer_steps":0,"files_written":0}
status="NATIVE_CUSTODY_PERMISSIONS_V1_HOLD"

def rows(q):
    return [r.asDict() for r in spark.sql(q).collect()]

def attempt(key,q):
    try:
        out=rows(q)
        m[key+"_ok"]=1
        return out
    except Exception as exc:
        text=str(exc).upper()
        m[key+"_ok"]=0
        m[key+"_denied"]=int("PERMISSION" in text or "INSUFFICIENT" in text or "NOT AUTHORIZED" in text)
        return None

try:
    if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":
        raise ValueError("private job")
    who=str(rows("SELECT current_user() AS u")[0]["u"])
    if not who or any(c in who for c in "`'\\;"):
        raise ValueError("identity")
    m["identity_is_vincent_runner"]=int(who==RUNNER)
    m["identity_is_person"]=int("@" in who)
    m["identity_in_admins"]=int(bool(rows("SELECT is_member('admins') AS a")[0]["a"]))

    def volume(tag,name):
        out=attempt(tag+"_lookup",f"SELECT volume_owner FROM {CAT}.information_schema.volumes WHERE volume_schema='{SCH}' AND volume_name='{name}'")
        m[tag+"_visible"]=int(bool(out))
        if out:
            m[tag+"_owned_by_identity"]=int(str(out[0]["volume_owner"])==who)
        m[tag+"_mounted"]=int(os.path.isdir(f"/Volumes/{CAT}/{SCH}/{name}"))

    def grants(tag,principal,securable):
        out=attempt(tag,f"SHOW GRANTS `{principal}` ON {securable}")
        if out is None:
            return
        m[tag+"_rows"]=len(out)
        for r in out:
            low={k.lower():v for k,v in r.items()}
            act=str(low.get("actiontype","")).upper().replace("_"," ")
            level=str(low.get("objecttype","")).lower()
            if act in WANT and level in ("metastore","catalog","schema","database","volume"):
                m[tag+"_"+WANT[act]+"_at_"+("schema" if level=="database" else level)]=1

    volume("parent",PARENT_VOL)
    volume("cand_before",CAND_VOL)
    for who_tag,principal in (("me",who),("everyone","account users")):
        grants(who_tag+"_cat",principal,f"CATALOG {CAT}")
        grants(who_tag+"_sch",principal,f"SCHEMA {CAT}.{SCH}")
        grants(who_tag+"_parent",principal,f"VOLUME {CAT}.{SCH}.{PARENT_VOL}")
    if not m["cand_before_visible"]:
        attempt("create",f"CREATE VOLUME IF NOT EXISTS {CAT}.{SCH}.{CAND_VOL} COMMENT 'Vincent candidate and resume checkpoints. Never parents.'")
    volume("cand_after",CAND_VOL)
    if m["cand_after_visible"]:
        grants("me_cand",who,f"VOLUME {CAT}.{SCH}.{CAND_VOL}")
    status="NATIVE_CUSTODY_PERMISSIONS_V1_COMPLETE"
except Exception as exc:
    status="NATIVE_CUSTODY_PERMISSIONS_V1_HOLD_"+type(exc).__name__
m["elapsed_s"]=round(time.monotonic()-start,3)
dbutils.notebook.exit(json.dumps({"status":status,"execution_device":"cpu","quality_claim_allowed":False,"promotion_allowed":False,
    "quality_gate":{"status":status,"result":m}},sort_keys=True,allow_nan=False))
