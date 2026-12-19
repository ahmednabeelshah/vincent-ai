"""Bounded blockwise FP32 AdamW from the complete gradient spool.
Experimental exact path. No mutation until all raw gradients captured.
Per-tensor integrity checks, global clipping and clocks preserved.
Scratch failure discards the entire disposable candidate."""
import hashlib
import torch
from experiments.v9b_engine.optimizer import Adam
from .stream import check,digest,view

def region_hash(f,offset,size,block):
    h=hashlib.sha256();f.seek(offset)
    for i in range(0,size,block):
        n=min(block,size-i);b=f.read(n);check(len(b)==n,"short scratch read");h.update(b)
    return h

def read_chunk(f,offset,n):
    t=torch.empty(n,dtype=torch.float32);raw=view(t);f.seek(offset)
    check(f.readinto(raw)==len(raw),"short chunk");return t

def write_chunk(f,offset,t):
    b=view(t);f.seek(offset);check(f.write(b)==len(b),"short chunk write")

class BlockAdam(Adam):
    def __init__(self,model,lr=3e-4,*,scratch=None,chunk_elements=2**20):
        check(type(chunk_elements)==int and 4096<=chunk_elements<=2**22 and chunk_elements%4096==0,"chunk bound")
        super().__init__(model,lr,storage="paged",scratch=scratch)
        self.chunk_elements=chunk_elements
    @torch.no_grad()
    def step_spooled(self,spool,max_norm=1.,audit=True):
        check(set(self.params)==set(spool.params) and all(spool.params[n] is p for n,p in self.params.items()),"optimizer identity")
        check(all(p.grad is None for p in self.params.values()),"resident gradients")
        norm,coef=spool.clip(max_norm);changed={};clipped={}
        for n,p in self.params.items():
            size=p.nbytes;offset=self.offset[n];go=spool.offset[n]
            # Validate raw gradient and old whole moment region before writing
            # this tensor. No forward or recomputation after any update starts.
            check(region_hash(spool.file,go,size,4*self.chunk_elements).hexdigest()==spool.hashes[n],"raw gradient integrity")
            prior=self.count.get(n,0);clock=prior+1
            if prior:
                check(region_hash(self.file,offset,2*size,4*self.chunk_elements).digest()==self.hashes[n],"moment integrity")
            before=digest(p) if audit else None
            ch=hashlib.sha256() if audit else None
            flat=p.view(-1)
            for i in range(0,p.numel(),self.chunk_elements):
                k=min(self.chunk_elements,p.numel()-i)
                g=read_chunk(spool.file,go+4*i,k);g.mul_(coef)
                if ch is not None:ch.update(view(g))
                if prior:
                    m=read_chunk(self.file,offset+4*i,k)
                    v=read_chunk(self.file,offset+size+4*i,k)
                else:
                    m=torch.zeros_like(g);v=torch.zeros_like(g)
                w=flat[i:i+k]
                w.mul_(1-self.lr*.01)
                m.lerp_(g,1-.9)
                v.mul_(.999).addcmul_(g,g,value=1-.999)
                denom=v.sqrt().div_((1-.999**clock)**.5).add_(1e-8)
                w.addcdiv_(m,denom,value=-(self.lr/(1-.9**clock)))
                write_chunk(self.file,offset+4*i,m);write_chunk(self.file,offset+size+4*i,v)
                del g,m,v,denom,w
            self.hashes[n]=region_hash(self.file,offset,2*size,4*self.chunk_elements).digest()
            self.count[n]=clock
            if audit:
                changed[n]=before!=digest(p);clipped[n]=ch.hexdigest()
        return dict(norm=float(norm),coef=float(coef),changed=changed,clipped=clipped)
