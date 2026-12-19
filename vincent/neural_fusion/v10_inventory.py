"""Fixed V10 private volume read-only inventory; standard library only."""
import hashlib
import json
import os
import stat
from pathlib import Path
from itertools import islice

LIMIT=1024**3
META=2*1024**2


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024**2),b""):
            h.update(chunk)
    return h.hexdigest()


def kind(path):
    try:
        s=path.lstat()
    except FileNotFoundError:
        return "absent"
    if stat.S_ISLNK(s.st_mode):return "invalid"
    if stat.S_ISDIR(s.st_mode):return "dir"
    if stat.S_ISREG(s.st_mode):return "file"
    return "invalid"


def children(root,limit):
    entries=list(islice(root.iterdir(),limit+1))
    if len(entries)>limit:raise ValueError("inventory entry bound")
    return entries


def meta(path):
    if kind(path)!="file" or path.stat().st_size>META:raise ValueError("invalid metadata")
    return json.loads(path.read_text())


def original(root):
    root=Path(root)
    result=dict(checkpoint_status="ABSENT",report_present=False,report_matches_manifest=False,provider_run_bound=False)
    k=kind(root)
    if k=="absent":return result
    if k!="dir":return dict(result,checkpoint_status="INVALID_PATH")
    try:
        entries=children(root,64)
        if any(kind(p)!="file" for p in entries):raise ValueError("invalid member")
        size=sum(p.stat().st_size for p in entries)
        result.update(file_count=len(entries),observed_bytes=size,report_present=kind(root/"v10-report.json")=="file")
        if size>LIMIT+META:return dict(result,checkpoint_status="INVENTORY_SIZE_BOUND")
        if kind(root/"VINCent_COMPLETE.json")=="absent" or kind(root/"provenance_manifest.json")=="absent":
            return dict(result,checkpoint_status="PARTIAL_NO_COMPLETION_MARKER")
        m=meta(root/"provenance_manifest.json");h=sha(root/"provenance_manifest.json")
        r=meta(root/"VINCent_COMPLETE.json")
        shards=m["shard_sha256"]
        if not isinstance(shards,dict) or not shards:raise ValueError("missing shards")
        expected={**shards,"config.json":m["config_sha256"],"model.safetensors.index.json":m["index_sha256"],
                  "tokenizer.json":m["tokenizer_file_sha256"],"provenance_manifest.json":h}
        if r.get("status")!="PRIVATE_CHECKPOINT_READBACK_VERIFIED" or r.get("manifest_sha256")!=h or r.get("files")!=expected or r.get("public_distribution") is not False:raise ValueError("marker")
        total=0
        for name,digest in expected.items():
            if not isinstance(name,str) or name in (".","..") or Path(name).name!=name or kind(root/name)!="file":raise ValueError("member")
            total+=(root/name).stat().st_size
            if total>LIMIT or sha(root/name)!=digest:raise ValueError("hash or size")
        if total!=r.get("bytes"):raise ValueError("bytes")
        result.update(checkpoint_status="STRUCTURAL_READBACK_VERIFIED",manifest_sha256=h)
        if result["report_present"]:
            report=meta(root/"v10-report.json")
            result.update(report_sha256=sha(root/"v10-report.json"),
                report_matches_manifest=report.get("checkpoint_manifest_sha256")==h and report.get("status")=="A10G_V10_FUNCTIONAL_FUSION_COMPLETED")
        return result
    except (ValueError,KeyError,TypeError,AttributeError):
        return dict(result,checkpoint_status="INVALID_OR_INCOMPLETE")


def continuation(root):
    root=Path(root)
    k=kind(root)
    if k=="absent":return {"status":"ABSENT"}
    if k!="dir":return {"status":"INVALID_PATH"}
    try:
        entries=children(root,8)
        if any(kind(p)!="dir" or p.name not in ("training","evaluation","candidates") for p in entries):
            raise ValueError("invalid continuation root")
        counts={}
        for p in entries:
            items=children(p,1024 if p.name!="candidates" else 8)
            if any(kind(item)!="dir" for item in items):raise ValueError("invalid member")
            counts[p.name]=len(items)
        return {"status":"PRESENT_NOT_FULLY_HASHED","record_counts":counts}
    except ValueError:
        return {"status":"INVALID_OR_BOUNDED"}


def inventory(volume):
    volume=Path(volume)
    if kind(volume)!="dir":raise ValueError("volume missing or invalid")
    try:
        s=os.statvfs(volume)
        mount={"available_bytes":s.f_bavail*s.f_frsize,"authoritative_remote_quota":False}
    except OSError:
        mount={"available_bytes":None,"authoritative_remote_quota":False}
    return {"status":"V10_READONLY_INVENTORY_COMPLETED","read_only":True,"training_performed":False,
        "gpu_requested":False,"original":original(volume/"native_sampled_functional_fusion_v10"),
        "continuation":continuation(volume/"native_sampled_functional_fusion_v10_resumable_v1"),
        "mount_observation":mount,"remote_storage_capacity_verified":False,
        "capacity_note":"Mount stats are not a provider quota or backing object-store capacity guarantee."}
