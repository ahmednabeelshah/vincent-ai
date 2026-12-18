"""Opt-in full-state private GitHub Releases transport, separate from v1.

Supports the observed 317-shard native full-state envelope without widening
the legacy 2-GiB/256-member protocol. No Actions, no credential extraction,
no new provider, deletion, overwrite, mutable latest pointer or promotion.
Private runtime is disabled unless fresh independently pinned admission exists.
Public CI tests inject a network-free fixture only.
"""
from contextlib import closing
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from . import checkpoint_custody as c
from .github_journal import GitHubStore, API, REPO_ID

MAX_TOTAL=8*1024**3
MAX_MEMBERS=998
TAG=re.compile(r"journal-full-v2-([a-f0-9]{64})-([a-f0-9]{40})-([0-9]{12})-([a-f0-9]{64})")
NAME=re.compile(r"part-[0-9]{4}\.safetensors|manifest\.json|COMPLETE")

def validate(doc):
    c.require(isinstance(doc,dict) and set(doc)=={"version","kind","binding","parent","source","step","previous","files"},"full schema")
    c.require(doc["version"]==2 and doc["kind"]=="full-native-release" and c.HEX.fullmatch(doc["binding"])
              and doc["parent"]==c.PARENT and c.COMMIT.fullmatch(doc["source"])
              and type(doc["step"]) is int and 0<doc["step"]<10**12
              and (doc["previous"] is None or c.HEX.fullmatch(doc["previous"])),"full lineage")
    fs=doc["files"]
    c.require(isinstance(fs,list) and 3<=len(fs)<=MAX_MEMBERS,"full member count")
    names=[];total=0
    for f in fs:
        c.require(isinstance(f,dict) and set(f)=={"name","size","sha256"} and NAME.fullmatch(f["name"])
                  and type(f["size"]) is int and 0<f["size"]<=c.MAX_FILE
                  and c.HEX.fullmatch(f["sha256"]),"full member contract")
        names.append(f["name"]);total+=f["size"]
    c.require(len(names)==len(set(names)) and {"manifest.json","COMPLETE"}<=set(names) and total<=MAX_TOTAL,"full size or membership")
    c.require(next(f["size"] for f in fs if f["name"]=="COMPLETE")==64
              and next(f["size"] for f in fs if f["name"]=="manifest.json")<=c.MAX_MANIFEST
              and len(c.encoded(doc))<=c.MAX_MANIFEST,"full marker bound")
    return c.sha(c.encoded(doc))

def manifest(folder,*,binding,source,previous):
    folder=Path(folder)
    c.require(folder.is_dir() and not folder.is_symlink(),"generation path")
    mf=c.file_spec(folder/"manifest.json");complete=c.file_spec(folder/"COMPLETE")
    c.require(mf["size"]<=c.MAX_MANIFEST and complete["size"]==64 and (folder/"COMPLETE").read_text()==mf["sha256"],"native marker")
    native=json.loads((folder/"manifest.json").read_text())
    c.require(native["identity"]==binding,"native binding")
    names=sorted(native["files"])
    c.require(all(re.fullmatch(r"part-[0-9]{4}\.safetensors",n) for n in names)
              and set(p.name for p in folder.iterdir())==set(names)|{"manifest.json","COMPLETE"},"native coverage")
    members=[c.file_spec(folder/n) for n in names]
    c.require(all([f["size"],f["sha256"]]==native["files"][f["name"]] for f in members),"native shard hash")
    doc={"version":2,"kind":"full-native-release","binding":binding,"parent":c.PARENT,"source":source,
         "step":native["step"],"previous":previous,"files":members+[mf,complete]}
    validate(doc)
    return doc

def transfer_plan(doc,existing=()):
    """Exact binary lower bound, plus caller-supplied metadata/transfer reserve."""
    validate(doc)
    sizes={f["name"]:f["size"] for f in doc["files"]}
    sizes[c.MARKER]=len(c.encoded(doc))
    existing=set(existing)
    c.require(existing<=set(sizes),"foreign existing assets")
    c.require(c.MARKER not in existing or existing==set(sizes),"committed marker missing members")
    total=sum(sizes.values());missing=sum(n for k,n in sizes.items() if k not in existing)
    return {"release_binary_bytes":total,"asset_count":len(sizes),"new_upload_bytes":missing,
            "readback_and_restore_bytes":2*total,"required_transfer_bytes":missing+2*total,
            "second_generation_reserve_bytes":total,"restore_scratch_bytes":sum(f["size"] for f in doc["files"])}

def checked_admission(admission,expected_sha256,now=None):
    """Verify protected receipt pin and exact freshness, never issue one."""
    c.require(c.HEX.fullmatch(expected_sha256) and c.sha(c.encoded(admission))==expected_sha256,"independent admission digest")
    for key in ("private_acl_verified","credential_scope_verified","zero_incremental_cost_verified",
                "provider_hard_no_paid_verified","immutable_releases_verified","single_writer_verified"):
        c.require(admission.get(key) is True,"private provider predicate")
    c.require(admission.get("repository_id")==REPO_ID and isinstance(admission.get("lease_id"),str)
              and len(admission["lease_id"])>=16,"private repository and lease")
    now=now or datetime.now(timezone.utc)
    try:
        start=datetime.fromisoformat(admission["issued_utc"]);end=datetime.fromisoformat(admission["expires_utc"])
        c.require(start.tzinfo is not None and end.tzinfo is not None and start<=now<end
                  and (end-start).total_seconds()<=3600,"stale admission")
    except (KeyError,TypeError,ValueError) as exc:
        raise ValueError("invalid or stale private admission") from exc
    for key in ("remaining_storage_bytes","storage_reserve_bytes","remaining_transfer_bytes",
                "transfer_reserve_bytes","remaining_scratch_bytes"):
        c.require(type(admission.get(key)) is int and admission[key]>0,"private capacity field")
    c.require(admission["remaining_storage_bytes"]>admission["storage_reserve_bytes"]
              and admission["remaining_transfer_bytes"]>admission["transfer_reserve_bytes"],"empty admitted capacity")
    return admission

class FullReleaseStore(GitHubStore):
    """Direct from already admitted private CPU principal; existing secret reader."""
    def __init__(self,binding,source,admission,expected_sha256,secret_reader,lease_check):
        c.private_scope()
        self.admission=checked_admission(admission,expected_sha256)
        c.require(callable(lease_check) and lease_check(admission["lease_id"]) is True,"exclusive lease")
        self.admission_pin=expected_sha256
        self.lease_check=lease_check
        self.storage=admission["remaining_storage_bytes"]
        super().__init__(binding,source,admission,secret_reader)

    def _lease(self):
        checked_admission(self.admission,self.admission_pin)
        c.require(self.lease_check(self.admission["lease_id"]) is True,"lease expired")

    def tag(self,step,identity):
        c.require(type(step) is int and 0<step<10**12 and c.HEX.fullmatch(identity),"full tag")
        return f"journal-full-v2-{self.binding}-{self.source}-{step:012d}-{identity}"

    def entries(self):
        out=[]
        for r in self._pages(API+"/releases"):
            m=TAG.fullmatch(r.get("tag_name",""))
            if m and m[1]==self.binding and m[2]==self.source:
                c.require(int(m[3])>0 and type(r.get("id")) is int,"full release")
                c.require(r.get("draft") is True or (r.get("draft") is False and r.get("immutable") is True),"mutable full checkpoint")
                out.append((int(m[3]),m[4],r))
        c.require(len({step for step,_,_ in out})==len(out),"full checkpoint fork")
        return sorted(out,key=lambda x:x[0])

    def _load(self,r):
        self.rel=r
        rows=list(self._pages(API+"/releases/"+str(r["id"])+"/assets",11))
        self.assets={a["name"]:a for a in rows}
        c.require(len(rows)==len(self.assets)<=MAX_MEMBERS+1 and all(n==c.MARKER or NAME.fullmatch(n) for n in self.assets),"full asset inventory")

    def bind(self,doc):
        identity=validate(doc)
        c.require(doc["binding"]==self.binding and doc["source"]==self.source,"foreign full state")
        self.check_repo();rows=self.entries()
        matched=next((r for s,k,r in rows if s==doc["step"] and k==identity),None)
        c.require(not any(s==doc["step"] and k!=identity for s,k,_ in rows),"full checkpoint fork")
        c.require(not rows or rows[-1][0]<=doc["step"],"older full state")
        earlier=[(s,k,r) for s,k,r in rows if s<doc["step"]]
        c.require((not earlier and doc["previous"] is None) or
                  (earlier and earlier[-1][1]==doc["previous"] and earlier[-1][2]["draft"] is False),"full ancestor mismatch")
        self.active,self.doc,self.rel,self.assets=identity,doc,None,{}
        if matched is not None:
            self._load(matched)
        plan=transfer_plan(doc,self.assets)
        for name,a in self.assets.items():
            self._asset(a,self._spec(name))
        return identity,plan

    def _verify_marker(self,identity,doc):
        with closing(self.read(identity,c.MARKER)) as f:
            raw=bytearray()
            n=len(c.encoded(doc))
            while len(raw)<=n:
                b=f.read(n+1-len(raw))
                if not b: break
                c.require(isinstance(b,bytes) and len(b)<=n+1-len(raw),"invalid marker stream")
                raw.extend(b)
        c.require(bytes(raw)==c.encoded(doc) and c.sha(raw)==identity,"full marker integrity")

    def _admit_plan(self,plan,root):
        self._lease()
        a=self.admission
        c.require(a["storage_reserve_bytes"]>=plan["second_generation_reserve_bytes"]
                  and self.storage-a["storage_reserve_bytes"]>=plan["new_upload_bytes"]
                  and self.remaining-a["transfer_reserve_bytes"]>=plan["required_transfer_bytes"]
                  and a["remaining_scratch_bytes"]>=plan["restore_scratch_bytes"]
                  and shutil.disk_usage(root).free>=plan["restore_scratch_bytes"],"full transfer or restore reserve")

    def publish_and_restore(self,folder,doc,restore_root,native_verify):
        """Verify local generation, preadmit full attempt, commit immutable release,
        independently stream restore, then call native schema verification. The
        caller must separately verify exact optimizer/RNG continuation.
        """
        self._lease()
        c.require(callable(native_verify),"native verifier required")
        root=Path(restore_root);root.mkdir(mode=0o700,parents=True,exist_ok=True)
        c.require(root.is_dir() and not root.is_symlink() and not root.stat().st_mode&0o077,"private restore root")
        c.require(manifest(folder,binding=self.binding,source=self.source,previous=doc["previous"])==doc,"full local source changed")
        identity,plan=self.bind(doc)
        target=root/f"g-{doc['step']:012d}-{identity[:32]}"
        c.require(not target.exists() and not target.is_symlink(),"restore target exists")
        self._admit_plan(plan,root)
        # Debit attempted physical writes conservatively prior to first mutation.
        self.storage-=plan["new_upload_bytes"]
        self.mkdir(identity)
        for spec in doc["files"]:
            self._lease()
            name=spec["name"]
            if not self.exists(identity,name):
                with (Path(folder)/name).open("rb") as f:
                    self.write(identity,name,f)
            with closing(self.read(identity,name)) as f:
                c.verify_stream(f,spec)
        if not self.exists(identity,c.MARKER):
            self.write(identity,c.MARKER,io.BytesIO(c.encoded(doc)))
        self._verify_marker(identity,doc)
        self._lease();self.check_repo()
        if self.rel["draft"]:
            r=self._json("PATCH",API+"/releases/"+str(self.rel["id"]),json={"draft":False,"make_latest":"false"})
            c.require(r.get("id")==self.rel["id"],"full release mismatch")
            self.rel=r
        c.require(self.rel.get("draft") is False and self.rel.get("immutable") is True,"nonimmutable full release")
        self._restore_immutable(identity,doc,root,target,native_verify)
        return {"identity":identity,"release_id":self.rel["id"],"plan":plan,"restored_path":str(target),
                "byte_exact_verified":True,"native_callback_completed":True,
                "native_next_update_verified":False,"auto_promoted":False}

    def _restore_immutable(self,identity,doc,root,target,native_verify):
        c.require(self.rel.get("draft") is False and self.rel.get("immutable") is True,"restore requires immutable release")
        with tempfile.TemporaryDirectory(prefix=".full-restore-",dir=root) as tmp:
            path=Path(tmp)/target.name;path.mkdir(mode=0o700)
            self._verify_marker(identity,doc)
            for spec in doc["files"]:
                self._lease()
                with closing(self.read(identity,spec["name"])) as f,(path/spec["name"]).open("xb") as out:
                    c.verify_stream(f,spec,out);out.flush();os.fsync(out.fileno())
            c.require(manifest(path,binding=self.binding,source=self.source,previous=doc["previous"])==doc,"full restoration changed")
            native_verify(path) # reviewed callback must raise on failure
            self._lease()
            os.rename(path,target)
            fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
            try: os.fsync(fd)
            finally: os.close(fd)

    def restore_pinned(self,doc,restore_root,native_verify):
        """Recover an independently pinned full manifest after writer interruption.
        Never select a mutable latest root or need the original local generation.
        """
        self._lease();self.check_repo()
        c.require(callable(native_verify),"native verifier required")
        identity=validate(doc)
        c.require(doc["binding"]==self.binding and doc["source"]==self.source,"restore foreign lineage")
        rows=self.entries()
        r=next((r for s,k,r in rows if s==doc["step"] and k==identity),None)
        c.require(r is not None and r["draft"] is False and r["immutable"] is True,"pinned immutable release absent")
        self.active,self.doc=identity,doc
        self._load(r)
        plan=transfer_plan(doc,self.assets)
        c.require(plan["new_upload_bytes"]==0,"incomplete pinned release")
        for name,a in self.assets.items():
            self._asset(a,self._spec(name))
        root=Path(restore_root);root.mkdir(mode=0o700,parents=True,exist_ok=True)
        c.require(root.is_dir() and not root.is_symlink() and not root.stat().st_mode&0o077,"private restore root")
        target=root/f"g-{doc['step']:012d}-{identity[:32]}"
        c.require(not target.exists() and not target.is_symlink(),"restore target exists")
        a=self.admission
        c.require(self.remaining-a["transfer_reserve_bytes"]>=plan["release_binary_bytes"]
                  and a["remaining_scratch_bytes"]>=plan["restore_scratch_bytes"]
                  and shutil.disk_usage(root).free>=plan["restore_scratch_bytes"],"full pinned restore capacity")
        self._restore_immutable(identity,doc,root,target,native_verify)
        return {"identity":identity,"release_id":r["id"],"restored_path":str(target),
                "byte_exact_verified":True,"native_callback_completed":True,
                "native_next_update_verified":False,"auto_promoted":False}

    def restore_latest(self,journal,trainer):
        raise ValueError("full-state restoration requires independently pinned full manifest")
