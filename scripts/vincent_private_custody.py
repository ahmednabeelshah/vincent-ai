"""Private scoped snapshot custody; no public credentials/models and no overwrite.
A protected owner grant and provider-exclusive job are required by callers.
The directory backend must support exclusive creation and durable readback.
"""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import secrets
import shutil
import stat

from scripts.vincent_native_bridge import canonical,digest,require,pin,private_runtime,validate_state,initial

# Private volume, not the immutable parent volume. Deployment must provision
# and verify this location's ACL first; this code never creates a metastore volume.
PRIVATE_VOLUME=Path("/Volumes/workspace/default/vincent_research_state")
LIMIT=128*1024**2
TOTAL_LIMIT=512*1024**2
CHUNK=1024**2


def safe_dir(path):
    p=Path(path)
    require(p.is_absolute() and p.is_dir() and p.resolve()==p and not p.is_symlink(),"canonical custody directory")
    return p


def file_hash(p,limit):
    with os.fdopen(os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK),"rb") as f:
        st=os.fstat(f.fileno())
        require(stat.S_ISREG(st.st_mode) and 0<st.st_size<=limit,"custody file bound")
        h=hashlib.file_digest(f,"sha256").hexdigest()
        require(os.fstat(f.fileno()).st_size==st.st_size,"custody file changed")
        return st.st_size,h


def write_exclusive(dest,data):
    with os.fdopen(os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),"wb") as f:
        f.write(data);f.flush();os.fsync(f.fileno())
    require(dest.read_bytes()==data,"durable marker readback")


class DirectoryStore:
    """Append only. A partially created record stays a blocker, never silently skipped.
    Exclusivity is also enforced by a provider-approved single writer. This
    local CAS is not a distributed lock or evidence of volume ACLs.
    """
    def __init__(self,root,*,grant,fixture=False):
        if fixture:
            require(Path(root).is_relative_to(Path("/tmp")),"fixture must use synthetic temporary storage")
        else:
            private_runtime()
            require(Path(root)==PRIVATE_VOLUME and all(grant.get(k) is True for k in
                    ("private_acl_verified","durable_checkpoint_verified","single_writer_verified","free_only_verified")),
                    "protected storage grant required")
        self.root=safe_dir(root)
        self.generation=0
        self.prev=None

    def records(self):
        files=sorted(self.root.glob("journal-*.json"))
        require(len(files)<=10000,"journal bound")
        return files

    def load(self):
        prev=None;s=initial();generation=0
        for index,p in enumerate(self.records(),1):
            require(p.name==f"journal-{index:08d}.json","journal gap")
            size,_=file_hash(p,256*1024)
            raw=p.read_bytes();require(len(raw)==size,"journal read")
            obj=json.loads(raw)
            require(canonical(obj)==raw and set(obj)=={"generation","previous","state"}
                    and obj["generation"]==index and obj["previous"]==prev,"journal chain")
            s=validate_state(obj["state"]);prev=digest(obj);generation=index
        self.generation,self.prev=generation,prev
        return s

    def save(self,state):
        validate_state(state)
        # Refuse concurrent/stale writers; no overwrite, no lock expiration.
        require(len(self.records())==self.generation,"stale journal generation")
        doc={"generation":self.generation+1,"previous":self.prev,"state":state}
        raw=canonical(doc);require(len(raw)<=256*1024,"journal size")
        dest=self.root/f"journal-{self.generation+1:08d}.json"
        write_exclusive(dest,raw)
        self.generation+=1;self.prev=digest(doc)

    def snapshot(self,src,*,plan,parent,step,expected,eligible=False):
        require(pin(plan) and pin(parent) and pin(expected) and type(step) is int and step>0
                and type(eligible) is bool,"snapshot lineage")
        src=Path(src);size,h=file_hash(src,LIMIT)
        require(h==expected,"source snapshot digest")
        doc=dict(schema=1,plan=plan,parent=parent,step=step,sha256=h,bytes=size,
                 eligible_research=eligible)
        identity=digest(doc)
        data=self.root/(identity+".snapshot");marker=self.root/(identity+".commit.json")
        if marker.exists():
            require(self.manifest(identity)==doc,"snapshot marker collision")
            return identity
        used=sum(p.stat().st_size for p in self.root.glob("*.snapshot"))
        require(used+size<=TOTAL_LIMIT,"private snapshot storage budget")
        if not data.exists():
            with src.open("rb") as a,os.fdopen(os.open(data,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),"wb") as b:
                shutil.copyfileobj(a,b,CHUNK);b.flush();os.fsync(b.fileno())
        require(file_hash(data,LIMIT)==(size,h),"private snapshot readback mismatch")
        write_exclusive(marker,canonical(doc))
        require(self.manifest(identity)==doc,"checkpoint commit readback")
        return identity

    def manifest(self,identity):
        require(pin(identity),"checkpoint id")
        p=self.root/(identity+".commit.json")
        size,_=file_hash(p,8192)
        raw=p.read_bytes();doc=json.loads(raw)
        require(len(raw)==size and canonical(doc)==raw and digest(doc)==identity
                and set(doc)=={"schema","plan","parent","step","sha256","bytes","eligible_research"}
                and doc["schema"]==1 and all(pin(doc[k]) for k in ("plan","parent","sha256"))
                and type(doc["step"]) is int and doc["step"]>0
                and type(doc["bytes"]) is int and 0<doc["bytes"]<=LIMIT
                and type(doc["eligible_research"]) is bool,"checkpoint marker")
        require(file_hash(self.root/(identity+".snapshot"),LIMIT)==(doc["bytes"],doc["sha256"]),"checkpoint corruption")
        return doc

    def restore(self,identity,dest,*,plan,parent):
        doc=self.manifest(identity)
        require(doc["plan"]==plan and doc["parent"]==parent,"checkpoint lineage")
        with (self.root/(identity+".snapshot")).open("rb") as a,os.fdopen(os.open(dest,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o600),"wb") as b:
            shutil.copyfileobj(a,b,CHUNK);b.flush();os.fsync(b.fileno())
        require(file_hash(Path(dest),LIMIT)==(doc["bytes"],doc["sha256"]),"restored snapshot digest")
        return doc
