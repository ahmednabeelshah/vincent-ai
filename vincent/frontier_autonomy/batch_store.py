"""CAS persistence for the isolated, public batch state branch."""
from __future__ import annotations
import base64
import fcntl
import hashlib
import json
import os
import re
import tempfile
import urllib.error
import urllib.request
from pathlib import Path

REPO="ahmednabeelshah/vincent-ai"
BRANCH="research/vincent-multi-ai-batch-state-20261226"
PREFIX="frontier_state/multi_ai_batch"
MAX_BYTES=1_000_000

def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def digest(obj):
    return hashlib.sha256(canonical(obj)).hexdigest()

def blob(raw):
    return hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\x00"+raw,usedforsecurity=False).hexdigest()

def checked_name(name):
    if name not in ("ledger.json","inbox.json") and not re.fullmatch(r"receipts/[a-f0-9]{64}\.json",name):
        raise ValueError("Unapproved state path")
    return name

class LocalStore:
    def __init__(self,root):
        self.root=Path(root)
        self.root.mkdir(parents=True,exist_ok=True)
    def read(self,name):
        p=self.root/checked_name(name)
        if not p.exists(): return None,None
        raw=p.read_bytes()
        if len(raw)>MAX_BYTES: raise ValueError("State bound exceeded")
        return json.loads(raw),blob(raw)
    def cas(self,name,expected,value):
        p=self.root/checked_name(name)
        p.parent.mkdir(parents=True,exist_ok=True)
        raw=canonical(value)
        if len(raw)>MAX_BYTES: raise ValueError("State bound exceeded")
        with (self.root/".cas.lock").open("a+") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if self.read(name)[1]!=expected: return False
            fd,tmp=tempfile.mkstemp(dir=p.parent)
            try:
                with os.fdopen(fd,"wb") as f:
                    f.write(raw); f.flush(); os.fsync(f.fileno())
                os.replace(tmp,p)
            finally:
                if os.path.exists(tmp): os.unlink(tmp)
        return True

class GitStore:
    def __init__(self,token):
        if not token: raise ValueError("GitHub state credential absent")
        self.token=token
    def req(self,method,path,data=None):
        req=urllib.request.Request("https://api.github.com/repos/"+REPO+path,
            data=None if data is None else canonical(data),method=method,
            headers={"Authorization":"Bearer "+self.token,"Accept":"application/vnd.github+json",
                     "Content-Type":"application/json","User-Agent":"vincent-public-batch/1"})
        with urllib.request.urlopen(req,timeout=8) as r:
            raw=r.read(2_000_001)
        if len(raw)>2_000_000: raise ValueError("API response bound exceeded")
        return json.loads(raw)
    def read(self,name,ref=BRANCH):
        path="/contents/"+PREFIX+"/"+checked_name(name)
        try:
            obj=self.req("GET",path+"?ref="+ref)
        except urllib.error.HTTPError as e:
            if e.code==404: return None,None
            raise
        raw=base64.b64decode("".join(obj["content"].split()),validate=True)
        if len(raw)>MAX_BYTES or blob(raw)!=obj["sha"]: raise ValueError("State blob integrity/bound")
        return json.loads(raw),obj["sha"]
    def cas(self,name,expected,value):
        path="/contents/"+PREFIX+"/"+checked_name(name)
        raw=canonical(value)
        if len(raw)>MAX_BYTES: raise ValueError("State bound exceeded")
        body={"branch":BRANCH,"message":"Persist public batch research "+name,
              "content":base64.b64encode(raw).decode()}
        if expected is not None: body["sha"]=expected
        try:
            out=self.req("PUT",path,body)
        except urllib.error.HTTPError as e:
            if e.code in (409,422): return False
            raise
        commit=out["commit"]["sha"]
        expected_blob=blob(raw)
        if out["content"]["sha"]!=expected_blob or self.read(name,commit)[1]!=expected_blob:
            raise ValueError("Immutable state readback failed")
        return True
    def owner_open(self):
        return self.req("GET","/issues/17").get("state")=="open"
