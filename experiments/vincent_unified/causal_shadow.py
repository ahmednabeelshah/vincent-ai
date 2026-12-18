"""Isolated native-shaped causal memory extension. Public fixtures only.

Explicit per-sequence state; no persistent hooks or mutation of parent.
This is engineering qualification, NOT a trained/approved native architecture.
"""
import copy
import json
import sys
from time import perf_counter

if __name__=="__main__":
    from experiments.v9b_engine.resources import enter
    ADMISSION=enter(threads=2)

import torch
from torch import nn
from torch.nn import functional as F

class ExactResidual(torch.autograd.Function):
    @staticmethod
    def forward(ctx, parent, delta):
        return torch.where(delta==0,parent,parent+delta)
    @staticmethod
    def backward(ctx, grad):
        return grad,grad

class CausalShadow(nn.Module):
    """Native hidden-state analogue of dual addressed traces.

    No explicit symbolic key indices: learned latent address prototypes.
    This is distinct from the validated synthetic observed-key mechanism.
    Per-example state is rebuilt from the prefix; no checkpointed global
    sequence state. Inference cache and native mode/journal are NOT yet wired.
    """
    def __init__(self,width,rank=32,slots=8):
        super().__init__()
        self.rank=rank
        self.slots=slots
        self.input=nn.Linear(width,rank,bias=False)
        self.addresses=nn.Parameter(torch.randn(slots,rank)*.1)
        self.route=nn.Linear(rank,rank,bias=False)
        self.cell=nn.GRUCell(rank,rank)
        self.query=nn.Linear(rank,rank,bias=False)
        self.key=nn.Linear(rank,rank,bias=False)
        self.out=nn.Linear(rank,width,bias=False)
        nn.init.zeros_(self.out.weight)

    def read_prefix(self,hidden):
        x=self.input(hidden)
        b,t,d=x.shape
        address=self.addresses.unsqueeze(0).expand(b,-1,-1)
        fast=torch.zeros_like(address)
        slow=torch.zeros_like(address)
        occupancy=x.new_zeros(b,self.slots,1)
        normalized=F.normalize(self.route(address),dim=-1)
        reads=[]
        for event in x.unbind(1):
            score=12*torch.einsum("bd,bsd->bs",F.normalize(self.route(event),dim=-1),normalized)
            write=score.softmax(-1).unsqueeze(-1)
            candidate=self.cell(event,(write*fast).sum(1))
            first=write*(1-occupancy)
            slow=slow+first*(candidate.unsqueeze(1)-slow)
            occupancy=occupancy+first
            fast=fast+write*(candidate.unsqueeze(1)-fast)
            memory=torch.cat((fast+address,slow-address),1)
            score=torch.einsum("bd,bsd->bs",self.query(event),self.key(memory))/d**.5
            reads.append(torch.einsum("bs,bsd->bd",score.softmax(-1),memory))
        return torch.stack(reads,1)

    def forward(self,parent,input_ids,*,enabled=False,labels=None,aux_loss_coef=.01):
        if not enabled:
            return parent(input_ids,labels=labels,aux_loss_coef=aux_loss_coef)
        # Adapter-only learning never touches parent gradients or optimizer.
        with torch.no_grad():
            base=parent(input_ids,labels=labels,aux_loss_coef=aux_loss_coef)
        hidden=base["hidden"].detach()
        read=self.read_prefix(hidden)
        delta=F.linear(self.out(read),parent.lm_head.weight.detach())
        logits=ExactResidual.apply(base["logits"],delta)
        result=dict(base,logits=logits)
        if labels is not None:
            ce=F.cross_entropy(logits[:,:-1,:].contiguous().view(-1,logits.size(-1)),
                               labels[:,1:].contiguous().view(-1),ignore_index=-100)
            result.update(ce_loss=ce,loss=ce+aux_loss_coef*base["aux_loss"])
        return result

def same(a,b):
    return torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                       b.detach().contiguous().reshape(-1).view(torch.uint8))

def main():
    from experiments.v9b_engine.workload import fixture,tensors,stress
    print("U_NATIVE_SHADOW_ADMISSION",json.dumps(ADMISSION),flush=True)
    torch.manual_seed(61691)
    parent,info=fixture(.03,61691)
    parent.eval()
    frozen=tensors(parent.state_dict().items())
    x,y=stress(2,12)
    m=CausalShadow(parent.d_model)
    ref=parent(x,labels=y)
    off=m(parent,x,labels=y)
    on=m(parent,x,enabled=True,labels=y)
    for k in ("logits","hidden","loss","ce_loss","aux_loss"):
        assert same(ref[k],off[k]),("disabled",k)
        assert same(ref[k],on[k]),("initial enabled",k)
    assert ref["routing_weights"]==on["routing_weights"]
    # Prefix causality is verified at the isolated memory module boundary.
    h=ref["hidden"].detach()
    r=m.read_prefix(h)
    altered=h.clone(); altered[:,6:]+=1
    assert same(r[:,:6],m.read_prefix(altered)[:,:6])
    assert same(r,m.read_prefix(h))
    assert torch.allclose(r.flip(0),m.read_prefix(h.flip(0)),atol=1e-6,rtol=1e-5)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    def step(module,optimizer):
        optimizer.zero_grad(set_to_none=True)
        out=module(parent,x,enabled=True,labels=y)
        out["loss"].backward()
        grad=float(module.out.weight.grad.norm())
        assert grad>0 and all(p.grad is None for p in parent.parameters())
        optimizer.step()
        return grad,float(out["loss"].detach())
    start=perf_counter()
    g0,l0=step(m,opt)
    # In-memory state/AdamW continuation only; native DurableJournal
    # integration and mode switching remain separate qualification gates.
    clone=CausalShadow(parent.d_model)
    clone.load_state_dict(copy.deepcopy(m.state_dict()),strict=True)
    restored=torch.optim.AdamW(clone.parameters(),lr=.001)
    restored.load_state_dict(copy.deepcopy(opt.state_dict()))
    g1,l1=step(m,opt); g2,l2=step(clone,restored)
    assert g1==g2 and l1==l2
    assert tensors(m.state_dict().items())==tensors(clone.state_dict().items())
    for p,q in zip(m.parameters(),clone.parameters(),strict=True):
        for key in opt.state[p]:
            assert same(opt.state[p][key],restored.state[q][key]),key
    assert tensors(parent.state_dict().items())==frozen
    assert same(m(parent,x)["logits"],ref["logits"])
    assert not same(m(parent,x,enabled=True)["logits"],ref["logits"])
    print("U_NATIVE_SHADOW",json.dumps(dict(
        fixture_scale=.03,peers=info["peers"],blocks=info["blocks"],
        parent_parameters=sum(p.numel() for p in parent.parameters()),
        adapter_parameters=sum(p.numel() for p in m.parameters()),
        disabled_bit_parity=True,zero_initialized_bit_parity=True,
        prefix_causality=True,batch_permutation=True,repeat_reset=True,
        parent_unchanged=True,optimizer_state_continuation=True,
        projection_grad=[g0,g1],training_loss=[l0,l1],
        two_step_and_restore_s=perf_counter()-start,actual_weights=False)),flush=True)

if __name__=="__main__": main()
