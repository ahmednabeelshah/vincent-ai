# Databricks notebook source
"""Private repository delivery test; only a deterministic public synthetic blob.
No model, corpus, credentials or checkpoint export. No delete, overwrite,
Actions dispatch, service upgrade or paid compute. One idempotent release.
"""
import hashlib
import json
import os
import time
from urllib.parse import urlsplit

API="https://api.github.com/repos/ahmednabeelshah/vincent-checkpoints"
UPLOAD="https://uploads.github.com/repos/ahmednabeelshah/vincent-checkpoints"
TAG="autonomous-scoped-storage-fixture-v1"
NAME="synthetic-fixture.bin"
PAYLOAD=bytes(range(256))*256
PIN=hashlib.sha256(PAYLOAD).hexdigest()
start=time.monotonic()
metrics=dict(optimizer_steps=0,actual_model=False,actual_checkpoint_transferred=False,
             synthetic_only=True,remote_bytes_written=0,transfer_bound_bytes=4*len(PAYLOAD),
             remote_quota_verified=False,hard_no_paid_transfer_proven=False,
             promotion_allowed=False,stage="PRIVATE")

def require(ok,msg):
    if not ok:raise ValueError(msg)

def run():
    import requests
    require(os.getenv("GITHUB_ACTIONS")!="true" and
            os.getenv("VINCENT_CPU_PROFILE")!="github-public","private executor")
    token=dbutils.secrets.get("vincent-backup","github-token")
    require(isinstance(token,str) and len(token)>20,"credential")
    with requests.Session() as client:
        client.trust_env=False
        client.headers.update({"Authorization":"Bearer "+token,
            "Accept":"application/vnd.github+json","X-GitHub-Api-Version":"2022-11-28"})
        def call(method,url,code,**kw):
            require(time.monotonic()-start<120,"deadline")
            r=client.request(method,url,timeout=(10,25),allow_redirects=False,**kw)
            try:
                require(r.status_code in code,"HTTP "+str(r.status_code))
                return r.json()
            finally:r.close()
        metrics["stage"]="METADATA"
        repo=call("GET",API,{200})
        require(repo.get("id")==1498863129 and repo.get("private") is True and
                repo.get("archived") is False and repo.get("permissions",{}).get("push") is True,
                "private backup identity and push metadata")
        original=call("GET",API+"/releases/484448688",{200})
        require(original.get("immutable") is True and not original.get("draft") and
                sum(a["size"] for a in original["assets"])==872249716,"original release")
        # Inspect existing releases (including drafts) before creating a unique tag.
        rows=[]
        for page in range(1,11):
            part=call("GET",API+"/releases",{200},params={"per_page":100,"page":page})
            require(isinstance(part,list) and len(part)<=100,"inventory")
            rows.extend(r for r in part if r.get("tag_name")==TAG)
            if len(part)<100:break
        else:raise ValueError("inventory bound")
        require(len(rows)<=1,"duplicate release")
        metrics["stage"]="DRAFT"
        rel=rows[0] if rows else call("POST",API+"/releases",{201},
            json=dict(tag_name=TAG,name="Vincent synthetic storage qualification",
                      body="Deterministic 64 KiB non-model fixture. No private training state.",
                      target_commitish=repo["default_branch"],draft=True))
        require(rel.get("tag_name")==TAG and type(rel.get("id")) is int,"release identity")
        rid=rel["id"]
        metrics["release_id"]=rid
        assets=call("GET",API+f"/releases/{rid}/assets",{200},params={"per_page":100})
        require(isinstance(assets,list) and len(assets)<=1 and
                all(a["name"]==NAME for a in assets),"fixture assets only")
        metrics["stage"]="UPLOAD"
        if not assets:
            require(rel.get("draft") is True,"published release missing fixture")
            a=call("POST",UPLOAD+f"/releases/{rid}/assets",{201},params={"name":NAME},
                   headers={"Content-Type":"application/octet-stream","Content-Length":str(len(PAYLOAD))},
                   data=PAYLOAD)
            metrics["remote_bytes_written"]=len(PAYLOAD)
        else:a=assets[0]
        require(a.get("state")=="uploaded" and a.get("size")==len(PAYLOAD) and
                a.get("name")==NAME and a.get("digest")=="sha256:"+PIN and
                type(a.get("id")) is int,"asset binding")
        metrics["asset_id"]=a["id"]
        def readback():
            # Explicit redirect: never send the repository token to the signed
            # download endpoint. Refuse arbitrary redirect host or scheme.
            url=API+f"/releases/assets/{a['id']}"
            with client.get(url,headers={"Accept":"application/octet-stream"},
                            stream=True,allow_redirects=False,timeout=(10,25)) as r:
                if r.status_code==200:
                    b=r.raw.read(len(PAYLOAD)+1)
                else:
                    require(r.status_code in (302,303,307),"binary response")
                    loc=r.headers["Location"]
                    u=urlsplit(loc)
                    require(u.scheme=="https" and u.hostname in
                            ("release-assets.githubusercontent.com","objects.githubusercontent.com"),
                            "signed download host")
                    with requests.Session() as dl:
                        dl.trust_env=False
                        with dl.get(loc,stream=True,allow_redirects=False,timeout=(10,25)) as p:
                            require(p.status_code==200,"binary download")
                            b=p.raw.read(len(PAYLOAD)+1)
            require(len(b)==len(PAYLOAD) and hashlib.sha256(b).hexdigest()==PIN and b==PAYLOAD,
                    "binary readback")
        metrics["stage"]="READBACK"
        readback()
        metrics["draft_readback_exact"]=True
        if rel.get("draft"):
            rel=call("PATCH",API+f"/releases/{rid}",{200},
                     json={"draft":False,"make_latest":"false"})
        require(rel.get("id")==rid and rel.get("immutable") is True and not rel.get("draft"),
                "immutable publication")
        metrics["immutable_fixture_verified"]=True
        readback()
        metrics["published_readback_exact"]=True
        metrics["bytes_readback"]=2*len(PAYLOAD)
        metrics["fixture_sha256"]=PIN
        metrics["stage"]="COMPLETE"
        client.headers.pop("Authorization",None)
    del token

try:
    run()
    status="AUTONOMOUS_BACKUP_FIXTURE_COMPLETE"
except Exception as exc:
    status="AUTONOMOUS_BACKUP_FIXTURE_HOLD_"+metrics["stage"]+"_"+type(exc).__name__
metrics["elapsed_s"]=time.monotonic()-start
dbutils.notebook.exit(json.dumps(dict(status=status,execution_device="cpu",
    quality_claim_allowed=False,promotion_allowed=False,
    quality_gate=dict(status=status,result=metrics)),sort_keys=True,allow_nan=False))
