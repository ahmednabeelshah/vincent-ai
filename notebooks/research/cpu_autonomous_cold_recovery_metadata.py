# Databricks notebook source
"""Cold read of the prior public synthetic release from a new private CPU job.

Metadata-only grant diagnostics; no pilot-grant value or acceptance data read,
no model or corpus materialization, ACL alteration, training or remote writes.
A successful synthetic cold restore is not actual checkpoint custody admission.
"""
import hashlib
import itertools
import json
import os
import time
from urllib.parse import urlsplit

API="https://api.github.com/repos/ahmednabeelshah/vincent-checkpoints"
FIXTURE=bytes(range(256))*256
PIN="7daca2095d0438260fa849183dfc67faa459fdf4936e1bc91eec6b281b27e4c2"
START=time.monotonic()
r=dict(actual_model=False,actual_checkpoint_transferred=False,
       optimizer_steps=0,remote_bytes_written=0,bytes_readback=0,
       independent_verifier_proven=False,scientific_admission=False,
       promotion_allowed=False,paid_transfer_guarantee=False,
       acceptance_opened=False,synthetic_only=True,stage="PRIVATE")

def require(ok,msg):
    if not ok:raise ValueError(msg)

def bounded(seq):
    vals=list(itertools.islice(seq,1025))
    require(len(vals)<=1024,"metadata bound")
    return vals

def probe():
    import requests
    require(os.getenv("GITHUB_ACTIONS")!="true" and
            os.getenv("VINCENT_CPU_PROFILE")!="github-public","private CPU context")
    # This only inventories names of the previously identified grant keys.
    # No grant secrets, key names, ACL principal names, or provider errors reported.
    r["stage"]="GRANT_METADATA"
    try:
        rows=bounded(dbutils.secrets.list("vincent-backup"))
        names={x.key for x in rows}
        r["grant_key_inventory_visible"]=True
        r["existing_pilot_grant_key_visible"]="round7-pilot-admission" in names
        r["existing_audit_grant_key_visible"]="round7-audit-admission" in names
    except Exception as exc:
        r["grant_key_inventory_visible"]=False
        r["grant_key_metadata_error_type"]=type(exc).__name__
    try:
        from databricks.sdk import WorkspaceClient
        w=WorkspaceClient()
        acl=bounded(w.secrets.list_acls(scope="vincent-backup"))
        r["backup_scope_acl_visible"]=True
        r["backup_scope_acl_count"]=len(acl)
        r["backup_scope_manage_count"]=sum(getattr(a.permission,"value",a.permission)=="MANAGE" for a in acl)
    except Exception as exc:
        r["backup_scope_acl_visible"]=False
        r["backup_scope_acl_error_type"]=type(exc).__name__
    # Retrieve only the already-admitted, known synthetic release asset.
    # Do not copy the actual parent checkpoint or any private training state.
    r["stage"]="COLD_READ"
    token=dbutils.secrets.get("vincent-backup","github-token")
    require(isinstance(token,str) and len(token)>20,"credential")
    with requests.Session() as s:
        s.trust_env=False
        s.headers.update({"Authorization":"Bearer "+token,"Accept":"application/vnd.github+json",
                         "X-GitHub-Api-Version":"2022-11-28"})
        def get(path):
            require(time.monotonic()-START<100,"application deadline")
            with s.get(API+path,timeout=(8,15),allow_redirects=False) as a:
                require(a.status_code==200,"metadata HTTP")
                return a.json()
        repo=get("")
        require(repo.get("id")==1498863129 and repo.get("private") is True
                and not repo.get("archived"),"private custody identity")
        rel=get("/releases/488580294")
        require(rel["id"]==488580294 and rel.get("immutable") is True and
            rel.get("draft") is False and rel.get("tag_name")=="autonomous-scoped-storage-fixture-v1",
            "fixture release")
        assets=rel["assets"]
        require(len(assets)==1,"fixture inventory")
        a=assets[0]
        require(a["id"]==903455393 and a["name"]=="synthetic-fixture.bin" and
                a["size"]==len(FIXTURE) and a["digest"]=="sha256:"+PIN,"asset identity")
        with s.get(API+"/releases/assets/903455393",headers={"Accept":"application/octet-stream"},
                   timeout=(8,15),stream=True,allow_redirects=False) as resp:
            if resp.status_code==200:
                raw=resp.raw.read(len(FIXTURE)+1)
            else:
                require(resp.status_code in (302,303,307),"asset redirect")
                url=resp.headers["Location"]
                u=urlsplit(url)
                require(u.scheme=="https" and u.hostname in
                    ("release-assets.githubusercontent.com","objects.githubusercontent.com"),"download host")
                with requests.Session() as dl:
                    dl.trust_env=False
                    with dl.get(url,timeout=(8,15),stream=True,allow_redirects=False) as raw_resp:
                        require(raw_resp.status_code==200,"download")
                        raw=raw_resp.raw.read(len(FIXTURE)+1)
        require(raw==FIXTURE and hashlib.sha256(raw).hexdigest()==PIN,"exact cold read")
        r.update(bytes_readback=len(raw),fixture_sha256=PIN,cold_read_exact=True,
                 immutable_fixture_verified=True,previous_fixture_release_id=488580294)
        orig=get("/releases/484448688")
        require(orig["id"]==484448688 and orig["immutable"] is True and not orig["draft"] and
                sum(x["size"] for x in orig["assets"])==872249716,"original release unchanged")
        r["original_release_metadata_unchanged"]=True
        s.headers.pop("Authorization",None)
    del token
    r["stage"]="COMPLETE"

try:
    probe()
    status="AUTONOMOUS_COLD_RECOVERY_METADATA_COMPLETE"
except Exception as exc:
    status="AUTONOMOUS_COLD_RECOVERY_METADATA_HOLD_"+r["stage"]+"_"+type(exc).__name__
r["elapsed_s"]=time.monotonic()-START
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",
    quality_claim_allowed=False,promotion_allowed=False,
    quality_gate=dict(status=status,result=r)),sort_keys=True,allow_nan=False))
