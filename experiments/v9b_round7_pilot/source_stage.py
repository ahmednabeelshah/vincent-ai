"""Owner-side offline original source staging. No network, grant issuance, or compute.
Only exact historical training source files; never use on public CI with real data."""
import argparse,hashlib,json,os,stat
from pathlib import Path
from .admit import VOLUME,require,digest,private

SPEC=json.loads(Path(__file__).with_name("source-inventory.json").read_text())
DEST=VOLUME/"native_unification_inputs_v2/original_source"
MARKER="R7_SOURCE_COMPLETE.json"

def regular(root,rel,size):
    root=Path(root).absolute()
    p=root/rel
    require(not Path(rel).is_absolute() and ".." not in Path(rel).parts,"relative path")
    require(not any(q.is_symlink() for q in (p,*p.parents)) and p.is_file(),"regular file")
    require(p.stat().st_size==size,"file size")
    return p

def inspect(root,spec,guard=lambda:None):
    found={}
    for rel,pin in spec["files"].items():
        guard()
        p=regular(root,rel,pin["size"])
        # Git blob hash includes the header; SHA256 is recorded independently.
        gh=hashlib.sha1(f'blob {pin["size"]}\0'.encode());sh=hashlib.sha256();md=hashlib.md5()
        count=0
        with p.open("rb") as f:
            while True:
                b=f.read(1024*1024)
                if not b:break
                count+=len(b);require(count<=pin["size"],"size drift")
                gh.update(b);sh.update(b);md.update(b);guard()
        require(count==pin["size"] and gh.hexdigest()==pin["git_blob"],"blob mismatch")
        require(pin.get("sha256") in (None,sh.hexdigest()),"sha256 mismatch")
        require(pin.get("md5") in (None,md.hexdigest()),"md5 mismatch")
        found[rel]={"size":count,"sha256":sh.hexdigest(),"git_blob":gh.hexdigest()}
    return dict(schema=spec["schema"],historical_commit=spec["historical_commit"],files=found)

def verify_staged(root,spec=SPEC,guard=lambda:None):
    doc=inspect(root,spec,guard)
    marker=Path(root)/MARKER
    require(not marker.is_symlink() and marker.is_file() and marker.stat().st_size<=16384,"completion marker")
    require(json.loads(marker.read_text())==doc,"marker mismatch")
    return doc

def stage(source,dest,spec):
    source,dest=Path(source).absolute(),Path(dest).absolute()
    require(not dest.exists() and not dest.is_symlink() and not any(p.is_symlink() for p in dest.parents),"fresh destination")
    require(not dest.is_relative_to(source) and not source.is_relative_to(dest),"separate source")
    doc=inspect(source,spec)
    # Exclusive destination creation; on interruption leave incomplete state
    # untouched for owner reconciliation. No overwrite or deletion.
    dest.mkdir(mode=0o700,parents=False,exist_ok=False)
    for rel,pin in spec["files"].items():
        p=regular(source,rel,pin["size"]);out=dest/rel
        out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        with p.open("rb") as f,out.open("xb") as g:
            remaining=pin["size"]
            while remaining:
                b=f.read(min(1024*1024,remaining));require(bool(b),"truncated source")
                g.write(b);remaining-=len(b)
            require(not f.read(1),"source grew")
            g.flush();os.fsync(g.fileno())
    require(inspect(dest,spec)==doc and inspect(source,spec)==doc,"readback mismatch")
    with (dest/MARKER).open("x",encoding="utf-8") as f:
        json.dump(doc,f,sort_keys=True);f.flush();os.fsync(f.fileno())
    return verify_staged(dest,spec)

def bound_source(grant,guard=lambda:None):
    private()
    doc=verify_staged(DEST,SPEC,guard)
    require(grant.get("original_source_receipt_sha256")==digest(doc),"owner source receipt binding")
    return dict(files=len(doc["files"]),bytes=sum(x["size"] for x in doc["files"].values()),receipt_sha256=digest(doc))

def main():
    private();os.umask(0o077)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("stage","verify"))
    p.add_argument("--source",type=Path)
    a=p.parse_args()
    if a.action=="stage":
        require(a.source is not None,"owner-controlled source required")
        doc=stage(a.source,DEST,SPEC)
    else:
        require(a.source is None,"verify fixed destination")
        doc=verify_staged(DEST)
    print(json.dumps(dict(files=len(doc["files"]),bytes=sum(x["size"] for x in doc["files"].values()),receipt_sha256=digest(doc),grant_issued=False,training=False)))

if __name__=="__main__":main()
