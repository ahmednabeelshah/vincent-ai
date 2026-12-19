"""Causal content-history candidate, derived from the stronger public comparator.

No explicit symbolic keys, query-boundary oracle or future event. Current token
reads only preceding hidden states and is then eligible to write. Default-off
native readout; the synthetic classifier is not an actual-model quality proof.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .latent_memory import _ExactAdd


class CausalContent(nn.Module):
    def __init__(self,width,rank=32):
        super().__init__()
        if type(rank) is not int or not 1<=rank<=width:
            raise ValueError("content rank")
        self.width,self.rank=width,rank
        self.key=nn.Linear(width,rank,bias=False)
        self.query=nn.Linear(width,rank,bias=False)
        self.value=nn.Linear(width,rank,bias=False)
        self.select=nn.Linear(width,1)
        self.role=nn.Linear(width,1)
        self.output=nn.Linear(rank,width,bias=False)
        nn.init.zeros_(self.output.weight)

    def encode(self,h):
        return F.normalize(self.key(h),dim=-1),self.value(h),F.logsigmoid(self.select(h)).squeeze(-1)

    def read_all(self,h):
        if h.ndim!=3 or h.shape[1]<1 or h.shape[-1]!=self.width:
            raise ValueError("nonempty hidden prefix")
        k,v,w=self.encode(h)
        q=F.normalize(self.query(h),dim=-1)
        t=h.shape[1]
        index=torch.arange(t,device=h.device)
        valid=index[None,:]<index[:,None]
        rel=2*index[None,:]/(index[:,None]-1).clamp_min(1)-1
        logits=16*torch.einsum("btr,bsr->bts",q,k)+6*self.role(h).tanh()*rel+w[:,None,:]
        logits=logits.masked_fill(~valid, -torch.inf)
        # The first token has no history; avoid softmax(all -inf).
        logits=torch.where(index[None,:,None]==0,torch.zeros_like(logits),logits)
        weights=logits.softmax(-1)*valid
        return torch.einsum("bts,bsr->btr",weights,v)

    def forward(self,h):
        return _ExactAdd.apply(h,self.output(self.read_all(h)))


class ContentCache:
    """Single stream, fixed-capacity inference cache; never checkpointed/trained."""
    def __init__(self,module,capacity):
        if type(capacity) is not int or not 1<=capacity<=4096:
            raise ValueError("content cache capacity")
        self.module=module;self.capacity=capacity;self.length=0
        p=next(module.parameters())
        self.keys=p.new_empty(capacity,module.rank)
        self.values=p.new_empty(capacity,module.rank)
        self.weights=p.new_empty(capacity)
        self.versions=tuple((id(p),p._version) for p in module.parameters())

    @torch.no_grad()
    def step(self,h):
        m=self.module
        if m.training or tuple((id(p),p._version) for p in m.parameters())!=self.versions:
            raise ValueError("content cache stale or training")
        if tuple(h.shape)!=(1,m.width) or self.length>=self.capacity:
            raise ValueError("single stream event or capacity")
        t=self.length
        if t:
            q=F.normalize(m.query(h),dim=-1)
            rel=2*torch.arange(t,device=h.device)/(max(t-1,1))-1
            score=16*(q@self.keys[:t].T)+6*m.role(h).tanh()*rel+self.weights[:t]
            read=score.softmax(-1)@self.values[:t]
        else:
            read=h.new_zeros(1,m.rank)
        k,v,w=m.encode(h)
        self.keys[t].copy_(k[0]);self.values[t].copy_(v[0]);self.weights[t].copy_(w[0])
        self.length+=1
        delta=m.output(read)
        return torch.where(delta==0,h,h+delta)

    @property
    def bytes(self):
        return sum(x.nbytes for x in (self.keys,self.values,self.weights))


def attach_content(model,rank=32):
    if hasattr(model,"unified_memory"):
        raise ValueError("memory already attached")
    module=CausalContent(model.d_model,rank)
    model.add_module("unified_memory",module)
    return module
