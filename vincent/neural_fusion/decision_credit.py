"""Native first-divergence credit objective, developmental only.

The actual private diagnostic found no correct top-1 decisions, despite
nonzero signed contrast. This objective tests task-conditioned credit rather
than increasing training volume or selecting banks by gradient magnitude.
Conventional, paired and shuffled arms use identical native CE supervision.
No access to acceptance datasets, private source acquisition or execution.
"""
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from experiments.v9b_engine.workload import tensors

ARMS=("conventional","paired","shuffled")


@dataclass(frozen=True)
class DecisionPlan:
    batch: str
    positions: tuple
    targets: tuple
    paired_foils: tuple
    shuffled_foils: tuple
    supervised_tokens: int


def freeze_pairs(ids, labels, *, eos_id, pad_id):
    """Preregister adjacent train-only pairs with first differing *answer* token.

    Rows may have differing prompt lengths but must include the same initial
    answer prefix in each pair. Native labels are unshifted: token at position
    j is predicted by the causal logit at j-1. No EOS or padding target.
    Shuffle the foil multiset across pairs with no true target or true foil
    substitution; refuse a batch when a valid matched control does not exist.
    """
    if (ids.ndim!=2 or labels.shape!=ids.shape or ids.dtype!=torch.long
            or labels.dtype!=torch.long or len(ids)<4 or len(ids)%2!=0
            or ids.device.type!="cpu" or labels.device.type!="cpu"):
        raise ValueError("paired native CPU batch")
    if type(eos_id) is not int or type(pad_id) is not int or min(eos_id,pad_id)<0:
        raise ValueError("special token identity")
    rows=[]
    for x,y in zip(ids,labels,strict=True):
        kept=torch.nonzero(y.ne(-100),as_tuple=True)[0]
        if len(kept)<2 or int(kept[0])<=0 or int(kept[-1])-int(kept[0])+1!=len(kept):
            raise ValueError("contiguous nonempty answer supervision")
        if not torch.equal(x[kept],y[kept]) or bool((y[kept]<0).any()):
            raise ValueError("native unshifted label mismatch")
        start=int(kept[0]);rows.append((start,tuple(int(x) for x in y[kept])))
    positions=[];targets=[];foils=[]
    for i in range(0,len(rows),2):
        a,b=rows[i],rows[i+1]
        if tuple(ids[i,:a[0]].tolist())==tuple(ids[i+1,:b[0]].tolist()):
            raise ValueError("duplicate prompt")
        j=next((j for j,(x,y) in enumerate(zip(a[1],b[1])) if x!=y),None)
        if j is None or any(v in (eos_id,pad_id) for v in (a[1][j],b[1][j])):
            raise ValueError("no eligible content divergence")
        left,right=a[1][j],b[1][j]
        positions.extend((a[0]+j-1,b[0]+j-1))
        targets.extend((left,right));foils.extend((right,left))
    # Same foil multiset, shifted by complete pair blocks. No new targets,
    # no arbitrary wrong supervision in the CE objective.
    n=len(targets)
    shuffled=None
    for offset in range(2,n,2):
        candidate=foils[offset:]+foils[:offset]
        if all(c not in (a,b) for a,b,c in zip(targets,foils,candidate,strict=True)):
            shuffled=candidate;break
    if shuffled is None:
        raise ValueError("no matched shuffled foil control")
    return DecisionPlan(tensors([("ids",ids),("labels",labels)]),tuple(positions),tuple(targets),
                        tuple(foils),tuple(shuffled),int(labels[:,1:].ne(-100).sum()))


def credit_loss(model,ids,labels,plan,arm,*,memory_enabled=False):
    """One native forward, matched CE tokens, same contrast computation per arm."""
    if arm not in ARMS or not isinstance(plan,DecisionPlan) or tensors(
            [("ids",ids),("labels",labels)])!=plan.batch:
        raise ValueError("unregistered batch or arm")
    if len(ids)!=len(plan.positions) or min(plan.positions)<0 or max(plan.positions)>=ids.shape[1]-1:
        raise ValueError("causal decision position")
    out=model(ids,labels=labels,memory_enabled=memory_enabled)
    logits=out["logits"]
    if logits.ndim!=3 or logits.shape[:2]!=ids.shape:
        raise ValueError("native logits shape")
    # Every arm uses the same number of gather/softplus operations; CE-only
    # still gets zero-weight contrast and is measured, not assumed compute-matched.
    other=plan.shuffled_foils if arm=="shuffled" else plan.paired_foils
    if min(plan.targets+other)<0 or max(plan.targets+other)>=logits.shape[-1]:
        raise ValueError("target outside actual tokenizer")
    idx=torch.arange(len(ids),device=logits.device)
    pos=torch.tensor(plan.positions,device=logits.device)
    target=torch.tensor(plan.targets,device=logits.device)
    foil=torch.tensor(other,device=logits.device)
    if not torch.equal(labels[idx,pos+1],target):
        raise ValueError("target/logit alignment")
    margin=logits[idx,pos,target]-logits[idx,pos,foil]
    signed=margin.reshape(-1,2).mean(1)
    contrast=F.softplus(-signed).mean()
    loss=out["loss"]+(0. if arm=="conventional" else .5)*contrast
    if not bool(torch.isfinite(loss)):
        raise ValueError("nonfinite objective")
    return loss,{"ce":out["ce_loss"].detach(),"contrast":contrast.detach(),
                 "signed_margin":signed.detach(),"supervised_tokens":plan.supervised_tokens}
