"""Private, content-addressed checkpoint custody. No tokens or binary data in MCP.
Transport uses native volume access or an independently admitted owner SDK session.
The manifest is published last; every read verifies all bytes. No delete/overwrite.
"""
import argparse
from contextlib import closing
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

HOST = "https://dbc-4f65fcb3-c7e8.cloud.databricks.com"
VOLUME = "/Volumes/workspace/default/vincent_checkpoints/checkpoint_custody/v1"
SMOKE_VOLUME = "/Volumes/workspace/default/vincent_checkpoints/checkpoint_custody_smoke/v1"
PARENT = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
HEX = re.compile(r"[a-f0-9]{64}")
COMMIT = re.compile(r"[a-f0-9]{40}")
NAME = re.compile(r"(?:part-[0-9]{4}\.safetensors|manifest\.json|COMPLETE|Vincent-R4-retention-reconstructed-10-part-[123]\.bin)")
BLOCK = 1024*1024
MAX_FILE = 320*BLOCK
MAX_TOTAL = 2*1024*BLOCK
MAX_MANIFEST = 2*BLOCK
MARKER = "custody.json"

def require(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(b):
    return hashlib.sha256(b).hexdigest()

def encoded(doc):
    return json.dumps(doc, sort_keys=True, separators=(",",":"), allow_nan=False).encode()

def private_scope():
    require(os.environ.get("GITHUB_ACTIONS") != "true" and
            os.environ.get("VINCENT_CPU_PROFILE") != "github-public",
            "private checkpoint access denied on public runner")

def validate(doc):
    require(isinstance(doc,dict) and set(doc)=={"version","kind","parent","source","step","files","assembled_sha256"},
            "custody schema")
    require(doc["version"]==1 and doc["parent"]==PARENT and COMMIT.fullmatch(doc["source"] or "")
            and type(doc["step"]) is int and 1<=doc["step"]<10**12, "lineage")
    files=doc["files"]
    require(isinstance(files,list) and 1<=len(files)<=256,"file count")
    names=[]
    total=0
    for f in files:
        require(isinstance(f,dict) and set(f)=={"name","size","sha256"} and NAME.fullmatch(f["name"])
                and type(f["size"]) is int and 0<f["size"]<=MAX_FILE and HEX.fullmatch(f["sha256"]),"file contract")
        names.append(f["name"])
        total+=f["size"]
    require(len(names)==len(set(names)) and total<=MAX_TOTAL,"duplicate or oversized bundle")
    if doc["kind"]=="journal":
        require(doc["assembled_sha256"] is None and {"manifest.json","COMPLETE"}<=set(names)
                and all(n in ("manifest.json","COMPLETE") or n.endswith(".safetensors") for n in names)
                and len(names)>2,"journal format")
    elif doc["kind"]=="retention-r4":
        require(names==[f"Vincent-R4-retention-reconstructed-10-part-{i}.bin" for i in (1,2,3)]
                and HEX.fullmatch(doc["assembled_sha256"] or "") and doc["step"]==10,"legacy format")
        # Fixed, independently verified Round 4 custody receipt; never accept caller hashes.
        require(doc["source"]=="db4a0c16f9c31da2a0509de5336c17cb1023cbe4"
                and doc["assembled_sha256"]=="59c338af99087e1c7b550fe761676c3bc3338e22775dae72a60a800fbbec590b"
                and [(f["size"],f["sha256"]) for f in files]==[
                    (314572800,"44c3e72c87b417a4c9965534bdd987d964349fcdb913fd5ba7542576d9799cae"),
                    (314572800,"33221cbd3669e2eff3979236098daf49c84785573f9670be11fcd0bcb05d0977"),
                    (254333610,"48fe24fadba6a34e3daaf260f98ae1bde9781c9b863305c7df428d55f128f40a")],
                "legacy pin mismatch")
    else:
        raise ValueError("unknown checkpoint kind")
    return sha(encoded(doc))

def file_spec(path):
    require(path.is_file() and not path.is_symlink(),"regular file required")
    require(0<path.stat().st_size<=MAX_FILE,"file bound")
    with path.open("rb") as f:
        h=hashlib.file_digest(f,"sha256").hexdigest()
    return dict(name=path.name,size=path.stat().st_size,sha256=h)

def journal_manifest(folder,source):
    """Call only after the training journal has verified its committed generation."""
    folder=Path(folder)
    require(folder.is_dir() and not folder.is_symlink(),"journal folder")
    m=folder/"manifest.json"
    c=folder/"COMPLETE"
    mf=file_spec(m)
    require(mf["size"]<=MAX_MANIFEST and file_spec(c)["size"]==64 and c.read_text()==mf["sha256"],"journal marker")
    original=json.loads(m.read_text())
    names=sorted(original["files"])
    require(all(re.fullmatch(r"part-[0-9]{4}\.safetensors",n) for n in names)
            and set(p.name for p in folder.iterdir())==set(names)|{"manifest.json","COMPLETE"},"journal coverage")
    files=[file_spec(folder/n) for n in names]
    require(all([f["size"],f["sha256"]]==original["files"][f["name"]] for f in files),"journal integrity")
    doc=dict(version=1,kind="journal",parent=PARENT,source=source,step=original["step"],
             files=files+[mf,file_spec(c)],assembled_sha256=None)
    validate(doc)
    return doc

def retention_manifest():
    doc=dict(version=1,kind="retention-r4",parent=PARENT,source="db4a0c16f9c31da2a0509de5336c17cb1023cbe4",step=10,
             assembled_sha256="59c338af99087e1c7b550fe761676c3bc3338e22775dae72a60a800fbbec590b",files=[
        dict(name="Vincent-R4-retention-reconstructed-10-part-1.bin",size=314572800,sha256="44c3e72c87b417a4c9965534bdd987d964349fcdb913fd5ba7542576d9799cae"),
        dict(name="Vincent-R4-retention-reconstructed-10-part-2.bin",size=314572800,sha256="33221cbd3669e2eff3979236098daf49c84785573f9670be11fcd0bcb05d0977"),
        dict(name="Vincent-R4-retention-reconstructed-10-part-3.bin",size=254333610,sha256="48fe24fadba6a34e3daaf260f98ae1bde9781c9b863305c7df428d55f128f40a")])
    validate(doc)
    return doc

def verify_stream(stream,spec,output=None,total=None):
    h=hashlib.sha256()
    size=0
    while True:
        b=stream.read(BLOCK)
        if not b:
            break
        size+=len(b)
        require(size<=spec["size"],"oversized stream")
        h.update(b)
        if total is not None:
            total.update(b)
        if output is not None:
            output.write(b)
    require(size==spec["size"] and h.hexdigest()==spec["sha256"],"checkpoint byte mismatch")

def read_marker(store,identity):
    with closing(store.read(identity,MARKER)) as f:
        b=f.read(MAX_MANIFEST+1)
    require(len(b)<=MAX_MANIFEST,"marker bound")
    doc=json.loads(b)
    require(validate(doc)==identity and encoded(doc)==b,"marker identity mismatch")
    return doc

def verify(store,identity):
    require(HEX.fullmatch(identity),"checkpoint ID")
    doc=read_marker(store,identity)
    combined=hashlib.sha256() if doc["assembled_sha256"] else None
    for spec in doc["files"]:
        with closing(store.read(identity,spec["name"])) as f:
            verify_stream(f,spec,total=combined)
    if combined is not None:
        require(combined.hexdigest()==doc["assembled_sha256"],"assembled hash mismatch")
    return doc

def publish(store,folder,doc):
    identity=validate(doc)
    folder=Path(folder)
    require(folder.is_dir() and not folder.is_symlink(),"source folder")
    # Verify every local member before any remote mutation.
    for spec in doc["files"]:
        require(file_spec(folder/spec["name"])==spec,"local source mismatch")
    if doc["kind"]=="journal":
        require(journal_manifest(folder,doc["source"])==doc,"journal manifest mismatch")
    if store.exists(identity,MARKER):
        require(verify(store,identity)==doc,"immutable manifest mismatch")
        return identity
    store.mkdir(identity)
    combined=hashlib.sha256() if doc["assembled_sha256"] else None
    for spec in doc["files"]:
        name=spec["name"]
        if not store.exists(identity,name):
            with (folder/name).open("rb") as f:
                store.write(identity,name,f)
        # Resume only if the existing remote part passes full hash verification.
        with closing(store.read(identity,name)) as f:
            verify_stream(f,spec,total=combined)
    if combined is not None:
        require(combined.hexdigest()==doc["assembled_sha256"],"assembled hash mismatch")
    store.write(identity,MARKER,io.BytesIO(encoded(doc)))
    require(read_marker(store,identity)==doc,"manifest readback")
    return identity

def restore(store,identity,folder):
    doc=read_marker(store,identity)
    folder=Path(folder)
    folder.mkdir(mode=0o700,parents=True,exist_ok=True)
    require(folder.is_dir() and not folder.is_symlink() and not folder.stat().st_mode&0o077,"owner-only output")
    require(all(p.name in {f["name"] for f in doc["files"]}|{MARKER} for p in folder.iterdir()),"unexpected restore files")
    combined=hashlib.sha256() if doc["assembled_sha256"] else None
    for spec in doc["files"]:
        dest=folder/spec["name"]
        if dest.exists() or dest.is_symlink():
            require(file_spec(dest)==spec,"existing local file differs")
            with dest.open("rb") as f:
                verify_stream(f,spec,total=combined)
            continue
        # Local filesystem only: exclusive link avoids replacing any existing file.
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            part=Path(tmp)/"part"
            with closing(store.read(identity,spec["name"])) as f, part.open("xb") as out:
                verify_stream(f,spec,out,total=combined)
                out.flush()
                os.fsync(out.fileno())
            os.link(part,dest)
    if combined is not None:
        require(combined.hexdigest()==doc["assembled_sha256"],"assembled hash mismatch")
    # A restored native Journal generation must contain exactly its original
    # files; its own COMPLETE marker is sufficient. Do not add custody.json.
    if doc["kind"]=="journal":
        require(set(p.name for p in folder.iterdir())=={f["name"] for f in doc["files"]},
                "unexpected journal member")
        require(journal_manifest(folder,doc["source"])==doc,"restored journal mismatch")
        return doc
    marker=folder/MARKER
    if marker.exists() or marker.is_symlink():
        require(marker.is_file() and not marker.is_symlink() and marker.read_bytes()==encoded(doc),"restore marker mismatch")
    else:
        with marker.open("xb") as f:
            f.write(encoded(doc))
            f.flush()
            os.fsync(f.fileno())
    return doc

class VolumeStore:
    """In a private Databricks notebook only. Unity Catalog controls ACLs."""
    def __init__(self,root=VOLUME,*,smoke=False):
        private_scope()
        require(str(root)==(SMOKE_VOLUME if smoke else VOLUME),"fixed volume root")
        self.root=Path(root)
    def path(self,i,n=None):
        require(HEX.fullmatch(i) and (n is None or n==MARKER or NAME.fullmatch(n)),"fixed namespace")
        p=self.root/i
        require(not self.root.is_symlink() and not p.is_symlink(),"unsafe volume path")
        if n:
            p=p/n
            require(not p.is_symlink(),"unsafe member")
        return p
    def mkdir(self,i):
        self.path(i).mkdir(parents=True,exist_ok=True)
    def exists(self,i,n):
        return self.path(i,n).exists()
    def read(self,i,n):
        return self.path(i,n).open("rb")
    def write(self,i,n,f):
        with self.path(i,n).open("xb") as out:
            shutil.copyfileobj(f,out,BLOCK)
            out.flush()
            # Volume FUSE durability must be proven by independent readback.
            # No POSIX rename or flock assumption.

class SDKStore:
    """Owner-side transfer with existing OAuth profile; no secret in arguments."""
    def __init__(self,profile,cost_receipt):
        private_scope()
        # Independent owner evidence, not a claim that transfer is always free.
        p=Path(cost_receipt)
        require(p.is_file() and not p.is_symlink() and p.stat().st_size<=8192,"cost receipt required")
        r=json.loads(p.read_text())
        require(r.get("host")==HOST and r.get("volume")==VOLUME and r.get("zero_incremental_cost_verified") is True
                and r.get("provider_hard_no_paid_verified") is True and isinstance(r.get("evidence"),str)
                and len(r["evidence"].strip())>=12,"free transfer not admitted")
        from databricks.sdk import WorkspaceClient
        from databricks.sdk.errors import NotFound
        self.client=WorkspaceClient(profile=profile,auth_type="databricks-cli")
        require(self.client.config.host.rstrip("/")==HOST,"wrong workspace")
        self.files=self.client.files
        self.not_found=NotFound
    def path(self,i,n=None):
        require(HEX.fullmatch(i) and (n is None or n==MARKER or NAME.fullmatch(n)),"fixed namespace")
        return VOLUME+"/"+i+("/"+n if n else "")
    def mkdir(self,i):
        self.files.create_directory(self.path(i))
    def exists(self,i,n):
        try:
            self.files.get_metadata(self.path(i,n))
            return True
        except self.not_found:
            return False
    def read(self,i,n):
        return self.files.download(self.path(i,n)).contents
    def write(self,i,n,f):
        self.files.upload(self.path(i,n),f,overwrite=False,use_parallel=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("retention-id","upload-retention","upload-journal","verify","download"))
    p.add_argument("--profile")
    p.add_argument("--cost-receipt")
    p.add_argument("--folder")
    p.add_argument("--id")
    p.add_argument("--source")
    a=p.parse_args()
    private_scope()
    doc=retention_manifest()
    identity=validate(doc)
    if a.action=="retention-id":
        print(identity)
        return
    require(a.profile and a.cost_receipt,"owner OAuth profile and cost admission required")
    store=SDKStore(a.profile,a.cost_receipt)
    if a.action in ("upload-retention","upload-journal"):
        require(a.folder,"local source folder required")
        if a.action=="upload-journal":
            require(a.source and COMMIT.fullmatch(a.source),"exact source commit required")
            doc=journal_manifest(a.folder,a.source)
        identity=publish(store,a.folder,doc)
    else:
        require(a.id and HEX.fullmatch(a.id),"checkpoint ID required")
        identity=a.id
        if a.action=="download":
            require(a.folder,"private local output required")
            restore(store,identity,a.folder)
        else:
            verify(store,identity)
    print(json.dumps(dict(status="VERIFIED",checkpoint_id=identity)))

if __name__=="__main__":
    try:
        main()
    except Exception as e:
        # Do not print SDK exception messages, URLs, paths, or credentials.
        raise SystemExit("Checkpoint custody failed: "+type(e).__name__) from None
