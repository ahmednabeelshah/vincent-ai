"""Layer-local comparisons of primary, auxiliary and cross-example gradients."""
from collections import defaultdict
import math

import torch
from torch.nn import functional as F

from experiments.v9b_engine.resources import require
from experiments.v9b_round5.learning import layers
from .repair import _group, _inputs


def _backward(model,row,auxiliary):
    require(row.split=="train","training-only derivative probe")
    x,y=_inputs(model,row)
    model.zero_grad(set_to_none=True)
    h,aux=layers(model,x,(),True)
    objective = .01*aux/len(model.layers) if auxiliary else F.cross_entropy(
        model.lm_head(h)[0,:-1],y[0,1:],ignore_index=-100)
    require(torch.isfinite(objective),"nonfinite probe")
    objective.backward()
    result={}
    for name,p in model.named_parameters():
        if auxiliary and ".router." not in name:
            continue
        require(p.grad is not None and torch.isfinite(p.grad).all(),"missing or nonfinite derivative")
        result[name]=p.grad.detach()
    model.zero_grad(set_to_none=True)
    return result


def _cosines(first, second):
    groups=defaultdict(list)
    for name,b in second.items():
        a=first[name]
        def dot(x,y):
            return float(torch.dot(x.flatten(),y.flatten()))
        groups[_group(name)].append((dot(a,a),dot(b,b),dot(a,b)))
    report={}
    for key,triples in groups.items():
        a,b,c=map(math.fsum,zip(*triples))
        require(all(math.isfinite(v) for v in (a,b,c)), "invalid gradient moment")
        value=c/math.sqrt(a*b) if a*b>0 else None
        report[key]=dict(current_norm=math.sqrt(a),comparison_norm=math.sqrt(b),
                         cosine=value,conflict=c<0, tensors=len(triples))
    return report


def inspect_pair(model,current,replay,guard):
    require(not model.training and all(p.grad is None and p.requires_grad for p in model.parameters()),
            "clean trainable parent required")
    try:
        with torch.random.fork_rng(devices=[]):
            guard()
            primary=_backward(model,current,False)
            guard()
            auxiliary=_cosines(primary,_backward(model,current,True))
            guard()
            other=_cosines(primary,_backward(model,replay,False))
            return dict(routers_vs_auxiliary=auxiliary,groups_vs_replay=other,
                        tensors=len(primary), nonzero=sum(bool(t.count_nonzero()) for t in primary.values()),
                        conflicting_groups=sum(row["conflict"] for row in other.values()))
    finally:
        model.zero_grad(set_to_none=True)
