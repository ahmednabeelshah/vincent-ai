"""Exact FP32 gradient spill for full-network CPU research.
All raw gradients complete and checked before any weight mutation.
Duplicate leaf hooks fail closed. Scratch is not a recovery checkpoint."""
from contextlib import contextmanager
import hashlib,os,tempfile
import torch
def check(ok,msg):
    if not ok:raise ValueError(msg)
def view(t):
    check(t.device.type=="cpu" and t.dtype==torch.float32 and t.is_contiguous(),"contiguous FP32 CPU tensor")
    return memoryview(t.detach().numpy()).cast("B")
def digest(t):return hashlib.sha256(view(t)).hexdigest()
class GradientSpool:
    def __init__(self,model,scratch):
        self.params=dict(model.named_parameters())
        check(len(self.params)==len(list(model.named_parameters(remove_duplicate=False))),"shared parameters")
        self.offset={};self.size=0
        for n,p in self.params.items():
            check(p.requires_grad and p.device.type=="cpu" and p.dtype==torch.float32 and p.is_contiguous(),"full FP32 graph")
            self.offset[n]=self.size;self.size+=p.nbytes
        self.file=tempfile.TemporaryFile(dir=scratch,buffering=0);self.file.truncate(self.size)
        self.hashes={};self.norms={};self.nonzero={};self.writing=False
    def close(self):self.file.close()
    def _hook(self,n,p):
        check(self.writing and n not in self.hashes and p.grad is not None,"duplicate or unexpected gradient")
        g=p.grad
        check(g.shape==p.shape and torch.isfinite(g).all(),"invalid gradient")
        raw=view(g)
        self.hashes[n]=hashlib.sha256(raw).hexdigest()
        self.norms[n]=torch.linalg.vector_norm(g,2)
        self.nonzero[n]=bool(torch.count_nonzero(g))
        self.file.seek(self.offset[n])
        check(self.file.write(raw)==len(raw),"incomplete gradient write")
        p.grad=None
    @contextmanager
    def capture(self):
        check(not self.writing and all(p.grad is None for p in self.params.values()),"clean gradient state")
        self.hashes.clear();self.norms.clear();self.nonzero.clear()
        handles=[];self.writing=True
        try:
            for n,p in self.params.items():
                handles.append(p.register_post_accumulate_grad_hook(lambda param,n=n:self._hook(n,param)))
            yield
            check(set(self.hashes)==set(self.params) and all(p.grad is None for p in self.params.values()),"incomplete full-network gradient")
            os.fdatasync(self.file.fileno())
            if hasattr(os,"posix_fadvise"):os.posix_fadvise(self.file.fileno(),0,self.size,os.POSIX_FADV_DONTNEED)
        finally:
            self.writing=False
            for h in handles:h.remove()
    def read(self,n):
        check(not self.writing and n in self.hashes,"gradient missing")
        g=torch.empty_like(self.params[n]);b=view(g);self.file.seek(self.offset[n])
        check(self.file.readinto(b)==len(b) and hashlib.sha256(b).hexdigest()==self.hashes[n],"gradient read integrity")
        return g
    def clip(self,max_norm=1.):
        check(set(self.hashes)==set(self.params) and max_norm>0,"complete gradient before clipping")
        total=torch.linalg.vector_norm(torch.stack([self.norms[n] for n in self.params]),2)
        check(torch.isfinite(total),"nonfinite global norm")
        return total,(max_norm/(total+1e-6)).clamp(max=1.)
    def step(self,opt,max_norm=1.,audit=True):
        check(set(opt.params)==set(self.params) and all(opt.params[n] is p for n,p in self.params.items()),"optimizer identity")
        norm,coef=self.clip(max_norm);changed={};clipped={}
        # All raw gradients exist before this loop. No forward or recomputation
        # after first optimizer write. Discard candidate on partial failure.
        for n,p in self.params.items():
            g=self.read(n);g.mul_(coef)
            if audit:clipped[n]=digest(g)
            before=digest(p) if audit else None
            p.grad=g;opt.step([n])
            if audit:changed[n]=before!=digest(p)
            del g
        return dict(norm=float(norm),coef=float(coef),changed=changed,clipped=clipped)
