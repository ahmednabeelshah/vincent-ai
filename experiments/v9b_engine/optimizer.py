"""Bounded, dense, single-tensor AdamW. Every gradient is computed before any write."""
from pathlib import Path
import hashlib
import tempfile
import torch

from .resources import require


class Adam:
    """FP32 moments live in memory or in a private rebuildable scratch file.

    No lossy compression. The scratch file is never a recovery checkpoint.
    The math order mirrors torch.optim.AdamW(foreach=False,fused=False).
    """
    def __init__(self, model, lr=0.0003, *, storage='ram', scratch=None):
        require(storage in ('ram','paged','sgd') and 0<lr<1, 'unknown optimizer or learning rate')
        self.storage=storage
        self.lr=lr
        self.params=dict(model.named_parameters())
        self.offset={}
        self.moments={}
        self.count={}
        self.hashes={}
        self.file=None
        size=0
        for name,p in self.params.items():
            require(p.is_contiguous() and p.dtype==torch.float32 and p.device.type=='cpu',
                    'dense contiguous CPU FP32 only')
            self.offset[name]=size
            size+=2*p.nbytes
        self.max_state=0 if storage=='sgd' else size
        if storage=='paged':
            self.file=tempfile.TemporaryFile(dir=scratch,buffering=0)
            self.file.truncate(size)

    def close(self):
        if self.file is not None:
            self.file.close()
        self.moments.clear()

    @property
    def resident(self):
        return sum(v.nbytes for item in self.moments.values() for v in item)

    def read(self,name):
        require(self.storage!='sgd','SGD is stateless')
        if name not in self.count:
            return torch.zeros_like(self.params[name]),torch.zeros_like(self.params[name])
        if self.storage=='ram':
            return self.moments[name]
        self.file.seek(self.offset[name])
        pair=torch.empty((2,*self.params[name].shape),dtype=torch.float32)
        view=memoryview(pair.numpy()).cast('B')
        require(self.file.readinto(view)==len(view) and
                hashlib.sha256(view).digest()==self.hashes[name], 'paged moment integrity')
        return tuple(pair.unbind())

    def write(self,name,step,m,v):
        if self.storage=='ram':
            self.moments[name]=(m,v)
        elif self.storage=='paged':
            self.file.seek(self.offset[name])
            h=hashlib.sha256()
            for tensor in (m,v):
                view=memoryview(tensor.contiguous().numpy()).cast('B')
                h.update(view)
                require(self.file.write(view)==len(view),'incomplete moment write')
            self.hashes[name]=h.digest()
        self.count[name]=step

    def items(self):
        if self.storage!='sgd':
            for name in self.params:
                if name in self.count:
                    m,v=self.read(name)
                    yield 'mean.'+name,m
                    yield 'variance.'+name,v

    @torch.no_grad()
    def step(self,active, *, audit=False):
        changed=[]
        for name in active:
            p=self.params[name]
            g=p.grad
            n=self.count.get(name,0)+1
            old=p.clone() if audit else None
            if self.storage=='sgd':
                p.mul_(1-self.lr*.01).add_(g,alpha=-self.lr)
                self.count[name]=n
            else:
                m,v=self.read(name)
                p.mul_(1-self.lr*.01)
                m.lerp_(g,1-.9)
                v.mul_(.999).addcmul_(g,g,value=1-.999)
                denom=v.sqrt().div_((1-.999**n)**.5).add_(1e-8)
                p.addcdiv_(m,denom,value=-(self.lr/(1-.9**n)))
                self.write(name,n,m,v)
                del m,v,denom
            if audit and not torch.equal(old,p):
                changed.append(name)
            p.grad=None
            del g,old
        return changed
