"""Separate full-network FP32 checkpoint format, local scratch only.
No private publication. Restore only into a disposable promoted B graph.
Optimizer state is exact AdamW, never A's frozen-weight checkpoint."""
import hashlib,json,os,re,tempfile,shutil
from pathlib import Path
import torch
from safetensors.torch import save_file,load_file
from .stream import check

FORMAT="vincent-b-full-fp32-adam-v1"
def sha(path):
    with open(path,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def sync(path):
    with open(path,"rb") as f:os.fsync(f.fileno())
def validate(model,opt,parent):
    check(re.fullmatch(r"[a-f0-9]{64}",parent) is not None,"parent identity")
    p=dict(model.named_parameters())
    check(model.config.get("experimental_full_network") is True and all(x.requires_grad and x.dtype==torch.float32 and x.device.type=="cpu" for x in p.values()),"B graph required")
    check(opt.storage in ("ram","paged") and set(opt.params)==set(p) and all(opt.params[n] is x for n,x in p.items()),"B optimizer identity")
    check(all(not n.endswith(("_q","_scale")) for n,_ in model.named_buffers()),"quantized remainder")
    return p
def save(model,opt,parent,dest):
    p=validate(model,opt,parent);dest=Path(dest)
    check(not dest.exists() and not dest.is_symlink(),"immutable destination")
    check(set(opt.count)==set(p) and len(set(opt.count.values()))==1 and min(opt.count.values())>0,"complete clock")
    stage=Path(tempfile.mkdtemp(prefix=".vincent-b-",dir=dest.parent))
    try:
        rows=[]
        for i,(n,w) in enumerate(p.items()):
            a,b=opt.read(n);f=stage/f"{i:04d}.safetensors"
            save_file(dict(weight=w.detach(),mean=a,variance=b),str(f));sync(f)
            rows.append(dict(name=n,file=f.name,sha256=sha(f),shape=list(w.shape)))
            del a,b
        manifest=dict(format=FORMAT,parent=parent,step=next(iter(opt.count.values())),lr=opt.lr,rows=rows)
        f=stage/"manifest.json";f.write_text(json.dumps(manifest,sort_keys=True,allow_nan=False));sync(f)
        check(not dest.exists(),"destination appeared")
        os.rename(stage,dest)
        return sha(dest/"manifest.json")
    finally:
        if stage.exists():shutil.rmtree(stage)
@torch.no_grad()
def restore_disposable(model,opt,parent,src,manifest_hash):
    p=validate(model,opt,parent);src=Path(src)
    check(not opt.count,"fresh optimizer required")
    f=src/"manifest.json"
    check(f.is_file() and not f.is_symlink() and sha(f)==manifest_hash,"manifest identity")
    m=json.loads(f.read_text());rows=m["rows"]
    check(m["format"]==FORMAT and m["parent"]==parent and m["lr"]==opt.lr and type(m["step"])==int and m["step"]>0,"checkpoint lineage")
    check(len(rows)==len(p) and [r["name"] for r in rows]==list(p),"parameter order")
    for i,r in enumerate(rows):
        name=r["name"];path=src/f"{i:04d}.safetensors"
        check(r["file"]==path.name and r["shape"]==list(p[name].shape) and path.is_file() and not path.is_symlink() and sha(path)==r["sha256"],"shard identity")
    for r in rows:
        name=r["name"];w=p[name];d=load_file(str(src/r["file"]),device="cpu")
        check(set(d)=={"weight","mean","variance"} and all(v.shape==w.shape and v.dtype==w.dtype and torch.isfinite(v).all() for v in d.values()),"shard tensor")
        w.copy_(d["weight"]);opt.write(name,m["step"],d["mean"],d["variance"])
        del d
    return m["step"]
