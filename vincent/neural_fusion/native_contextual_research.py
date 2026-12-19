"""Experimental model-neutral native integration primitives, not a production route.

Only captures Vincent's own contextual activations; source-native activation
extraction requires separately admitted paired representations. No implicit
source rights, full-layer transplant claim, checkpoint promotion or I/O.
"""
from contextlib import contextmanager
import copy
import hashlib
import math
import re
from typing import Mapping

import torch
from torch import nn
from torch.nn import functional as F

def _native(model):
    if model.config.get("source_backbone") is not None or model.config.get("external_model_routing") is not False:
        raise ValueError("Expected standalone model-neutral Vincent")
    if not model.peer_ids or len(set(model.peer_ids))!=len(model.peer_ids):
        raise ValueError("Invalid peer inventory")

def _ids(model,ids):
    if ids.ndim!=2 or ids.dtype!=torch.long or not 1<=ids.shape[0]<=16 or not 2<=ids.shape[1]<=min(model.max_seq_len,256):
        raise ValueError("Bounded native token batch required")
    if int(ids.min())<0 or int(ids.max())>=model.vocab_size:
        raise ValueError("Token outside native vocabulary")

def capture_native_context(model,ids,*,max_bytes=16*1024**2):
    """Read-only contextual layer/peer outputs on an explicitly bounded batch.
    Captures the native wrapped peer output, NOT publisher-model activations.
    Sparse routing may omit a peer; missing peers are returned as missing.
    """
    _native(model);_ids(model,ids)
    if not 0<max_bytes<=64*1024**2:raise ValueError("Capture byte bound")
    seen={};used=0;handles=[]
    def hook(name):
        def save(_m,_a,out):
            nonlocal used
            t=out[0] if isinstance(out,tuple) else out
            if not isinstance(t,torch.Tensor) or not torch.isfinite(t).all():
                raise ValueError("Invalid contextual tensor")
            if name in seen:raise ValueError("Repeated context capture")
            used+=t.numel()*t.element_size()
            if used>max_bytes:raise ValueError("Context byte cap exceeded")
            seen[name]=t.detach().cpu().clone()
        return save
    try:
        for i,l in enumerate(model.layers):
            handles.append(l.register_forward_hook(hook(f"layer:{i}")))
            for p in l.peers:
                handles.append(p.register_forward_hook(hook("peer:"+p.repo)))
        with torch.no_grad():out=model(ids)
    finally:
        for h in handles:h.remove()
    return out,seen,{"bytes":used,"peers_captured":sum(k.startswith("peer:") for k in seen),
                     "missing_peers":[p for p in model.peer_ids if "peer:"+p not in seen],
                     "publisher_native_context":False}

class StageBridge(nn.Module):
    def __init__(self,width,rank):
        super().__init__()
        self.down=nn.Linear(width,rank,bias=False)
        self.up=nn.Linear(rank,width,bias=False)
        self.gain=nn.Parameter(torch.zeros(()))
    def forward(self,x):
        return x+self.gain.to(x.dtype)*self.up(F.silu(self.down(x)))

class ContextualCandidate(nn.Module):
    """Isolated copied parent with stage-specific residual bridges.
    Exact zero-gain parity, no replacement of existing peer or checkpoint.
    Research wrapper only: not compatible with old native checkpoint loader.
    """
    def __init__(self,parent,rank=8):
        super().__init__();_native(parent)
        if not 1<=rank<=min(parent.d_model,64):raise ValueError("Bridge rank")
        self.base=copy.deepcopy(parent).requires_grad_(False)
        self.bridges=nn.ModuleList(StageBridge(parent.d_model,rank) for _ in parent.layers)
        ref=next(parent.parameters())
        self.bridges.to(device=ref.device,dtype=ref.dtype)
        self.peer_ids=parent.peer_ids
        self.config=copy.deepcopy(parent.config)
        self.rank=rank
    def forward(self,ids,**kwargs):
        _ids(self.base,ids)
        handles=[]
        def hook(bridge):
            def apply(_m,_a,out):
                h,aux,routes=out
                return bridge(h),aux,routes
            return apply
        try:
            for layer,bridge in zip(self.base.layers,self.bridges):
                handles.append(layer.register_forward_hook(hook(bridge)))
            return self.base(ids,**kwargs)
        finally:
            for handle in handles:handle.remove()

def validated_paired_context(source,student,*,source_keys,student_keys,admitted,source_revision):
    """Validate externally obtained paired context before training.
    Refuses missing rights admission or misaligned exact context identifiers.
    Does not certify that caller-supplied context truly originated at publisher.
    """
    if admitted is not True or not re.fullmatch("[0-9a-f]{40}",source_revision):
        raise PermissionError("Explicit source admission and immutable revision required")
    if tuple(source_keys)!=tuple(student_keys) or len(set(source_keys))!=len(source_keys):
        raise ValueError("Context identity/order mismatch")
    if source.ndim!=2 or student.ndim!=2 or len(source)!=len(student) or len(source)!=len(source_keys) or not 2<=len(source)<=4096:
        raise ValueError("Invalid paired context shape")
    if source.numel()+student.numel()>8*1024**2 or not torch.isfinite(source).all() or not torch.isfinite(student).all():
        raise ValueError("Invalid or oversized paired context")
    return source.detach(),student.detach()

def retention_loss(candidate,parent,new_ids,new_labels,replay_ids,replay_labels,*,temperature=2.,strength=.4):
    """New-task CE plus replay CE and old-logit preservation on replay tokens.
    Caller owns split, rights and old-parent immutability; no optimizer step here.
    """
    if not math.isfinite(temperature) or not .5<=temperature<=4 or not math.isfinite(strength) or not 0<=strength<=1:
        raise ValueError("Retention hyperparameters")
    for ids,labels in ((new_ids,new_labels),(replay_ids,replay_labels)):
        _ids(parent,ids)
        if labels.shape!=ids.shape or labels.dtype!=torch.long or not (labels[:,1:]!=-100).any():
            raise ValueError("Invalid supervised labels")
        mask=labels!=-100
        if ((labels[mask]<0)|(labels[mask]>=parent.vocab_size)).any():raise ValueError("Label outside vocabulary")
    new=candidate(new_ids,labels=new_labels)["ce_loss"]
    r=candidate(replay_ids,labels=replay_labels)
    with torch.no_grad():old=parent(replay_ids)["logits"]
    if old.shape!=r["logits"].shape:raise ValueError("Parent vocabulary mismatch")
    mask=replay_labels[:,1:]!=-100
    kl=F.kl_div(F.log_softmax(r["logits"][:,:-1][mask]/temperature,-1),
                F.softmax(old[:,:-1][mask]/temperature,-1),reduction="batchmean")*temperature**2
    loss=new+.5*r["ce_loss"]+strength*kl
    if not torch.isfinite(loss):raise ValueError("Nonfinite loss")
    return loss,{"new_ce":float(new.detach()),"replay_ce":float(r["ce_loss"].detach()),"old_kl":float(kl.detach())}

def paired_exact_report(expected,parent_answers,candidate_answers):
    """Strict aligned exact-match counts, not a frontier benchmark by itself."""
    if not expected or len(expected)!=len(parent_answers) or len(expected)!=len(candidate_answers):
        raise ValueError("Unaligned benchmark panel")
    if any(not isinstance(x,str) for seq in (expected,parent_answers,candidate_answers) for x in seq):
        raise ValueError("Expected text answers")
    a=[x.strip()==y.strip() for x,y in zip(parent_answers,expected)]
    b=[x.strip()==y.strip() for x,y in zip(candidate_answers,expected)]
    return {"total":len(a),"parent_correct":sum(a),"candidate_correct":sum(b),
            "wins":sum(not x and y for x,y in zip(a,b)),"regressions":sum(x and not y for x,y in zip(a,b)),
            "retained_correct":sum(x and y for x,y in zip(a,b)),"quality_accepted":False}
