"""Exact six-file input recovery within an admitted private CPU audit.
No credentials, provider administration, uploads, persistent writes, or external data.
Historical GitHub source metadata is pinned; validation/test paths are not fetched.
"""
import os,urllib.request,urllib.error
from pathlib import Path
from experiments.v9b_round7_pilot.admit import private,require,digest
from experiments.v9b_round7_pilot.source_stage import SPEC,DEST,inspect
REPO="https://raw.githubusercontent.com/ahmednabeelshah/vincent-ai/"
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):
        raise ValueError("redirect denied")

def _copy(response,out,size,guard):
    require(getattr(response,"status",None)==200,"source HTTP status")
    with out.open("xb") as f:
        remaining=size
        while remaining:
            guard();b=response.read(min(1024*1024,remaining))
            require(bool(b) and len(b)<=remaining,"source length")
            f.write(b);remaining-=len(b)
        require(not response.read(1),"source excess")

def fetch_exact(scratch,spec,guard,opener):
    scratch=Path(scratch)
    require(scratch.is_dir() and not scratch.is_symlink() and not any(scratch.iterdir()),"empty private scratch")
    for rel,pin in spec["files"].items():
        guard()
        require(not Path(rel).is_absolute() and ".." not in Path(rel).parts,"source path")
        out=scratch/rel
        out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
        # One immutable known read per asset; no caller URL or credential.
        req=urllib.request.Request(REPO+spec["historical_commit"]+"/"+rel,headers={"Accept-Encoding":"identity","User-Agent":"Vincent-reviewed-private-audit"})
        with opener.open(req,timeout=30) as response:
            _copy(response,out,pin["size"],guard)
    return inspect(scratch,spec,guard)

def acquire(scratch,guard):
    private()
    os.umask(0o077)
    if DEST.exists():
        # Existing private source takes precedence. Corruption is a hold,
        # never silently replaced by a different source.
        doc=inspect(DEST,SPEC,guard);raw=DEST;mode="existing_private_volume"
    else:
        # Same historical repository source, accessed only in the reviewed
        # private runtime. Provider egress denial remains authoritative.
        opener=urllib.request.build_opener(NoRedirect())
        doc=fetch_exact(scratch,SPEC,guard,opener);raw=scratch;mode="pinned_historical_read"
    return raw,dict(mode=mode,files=len(doc["files"]),bytes=sum(x["size"] for x in doc["files"].values()),source_manifest_digest=digest(doc),persistent_write=False)
