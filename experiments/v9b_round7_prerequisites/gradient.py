"""Read-only bounded gradient/update telemetry, no change to optimizer math."""
import math
import torch

def group(name):
    if name.startswith("embed."):return "embedding"
    if name.startswith("lm_head."):return "readout"
    if name.startswith("final_norm."):return "final_norm"
    if name.startswith("layers."):
        parts=name.split(".")
        if len(parts)<3 or parts[1] not in ("0","1","2"):raise ValueError("layer identity")
        kind="peer" if parts[2]=="peers" else "router" if "router" in parts[2] else "core"
        return f"layer{parts[1]}_{kind}"
    return "other"

@torch.no_grad()
def gradient_report(params,chunk=65536):
    if type(chunk) is not int or not 1<=chunk<=65536 or not params:raise ValueError("bounded telemetry")
    out={}
    for n,p in params.items():
        g=p.grad
        if g is None or g.shape!=p.shape or p.device.type!="cpu" or g.dtype!=torch.float32 or not g.is_contiguous():raise ValueError("complete dense CPU gradient")
        a=out.setdefault(group(n),dict(tensors=0,elements=0,nonzero=0,squared_norm=0.))
        a["tensors"]+=1;a["elements"]+=g.numel()
        for z in g.detach().view(-1).split(chunk):
            if not torch.isfinite(z).all():raise ValueError("nonfinite gradient")
            a["nonzero"]+=int(z.count_nonzero())
            a["squared_norm"]+=float(z.double().square().sum())
    for a in out.values():
        a["norm"]=math.sqrt(a.pop("squared_norm"))
        a["rms"]=a["norm"]/math.sqrt(a["elements"])
    return out

class UpdateMeter:
    """Exact one-tensor snapshot, only for a disposable copy. Bounded by
    tensor size; never snapshot the whole network or publish raw values."""
    def __init__(self,max_elements=2**22):
        if type(max_elements) is not int or not 1<=max_elements<=2**22:raise ValueError("snapshot budget")
        self.max_elements=max_elements;self.state=None
    @torch.no_grad()
    def begin(self,name,p):
        if self.state is not None or p.device.type!="cpu" or p.dtype!=torch.float32 or p.numel()>self.max_elements or not p.is_contiguous():raise ValueError("snapshot scope")
        if not torch.isfinite(p).all():raise ValueError("nonfinite weight")
        self.state=(name,p.detach().clone())
    @torch.no_grad()
    def finish(self,name,p):
        if self.state is None or self.state[0]!=name:raise ValueError("snapshot identity")
        old=self.state[1];self.state=None
        if old.shape!=p.shape or p.dtype!=old.dtype or p.device!=old.device or not torch.isfinite(p).all():raise ValueError("weight drift")
        total=base=0.;changed=0
        for a,b in zip(old.view(-1).split(65536),p.detach().view(-1).split(65536),strict=True):
            total+=float((b.double()-a.double()).square().sum())
            base+=float(a.double().square().sum());changed+=int((a!=b).sum())
        return dict(elements=p.numel(),changed=changed,delta_norm=math.sqrt(total),relative_norm=math.sqrt(total/base) if base else None)
