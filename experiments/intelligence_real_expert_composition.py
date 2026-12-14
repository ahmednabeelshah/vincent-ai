"""Scoped correction of failed real-expert job from run 49286003032.
All experiment settings unchanged; prior hash validation still required.
"""
import argparse, math, sys
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from intelligence_parallel_batch import evidence, emit

def real_experts(native):
    sys.path.insert(0,str(native))
    from vincent.neural_fusion.real_glm_expansion import load_batch
    a,_=evidence(native)
    specs,tensors,records=load_batch()
    # Existing sampled expert hashes, now reused for a different serial-composition experiment.
    prior={(e["repo"],e["revision"]):e["source_hashes"] for e in a["report"]["source_evidence"] if e["repo"] in specs and e.get("source_hashes") and e.get("kind")=="swiglu_expert"}
    assert len(prior)==2
    for r in records: assert r["source_hashes"]==prior[(r["repo"],r["revision"])]
    keys=sorted(tensors)
    assert len(keys)==2
    # Fixed normalized random bridge into the original hidden width. Full sampled
    # expert cores evaluated, not full source LLMs. Cache outputs once per arm.
    gen=torch.Generator().manual_seed(492)
    h=tensors[keys[0]]["gate_proj.weight"].shape[1]
    bridge=torch.randn(8,h,generator=gen)/math.sqrt(8)
    out=torch.randn(h,8,generator=gen)/math.sqrt(h)
    def operator(z,key,scramble=False):
        w=tensors[key];g=w["gate_proj.weight"];u=w["up_proj.weight"];d=w["down_proj.weight"]
        x=F.normalize(z@bridge,dim=-1)*math.sqrt(h)
        if scramble:
            # Matched weight marginal distributions; disrupt row correspondence.
            perm=torch.randperm(g.shape[0],generator=torch.Generator().manual_seed(83))
            u=u[perm]
        y=(F.silu(x@g.T)*(x@u.T))@d.T
        return F.normalize(y@out,dim=-1)*math.sqrt(8)
    x=torch.randn(256,8,generator=gen)
    y=(x[:,0]+x[:,1]*x[:,2]-x[:,3]>0).long()
    # Disjoint rows; frozen features of serial, reversed, scrambled, and identity controls.
    with torch.no_grad():
        features={"serial":operator(operator(x,keys[0]),keys[1]),
                  "reversed":operator(operator(x,keys[1]),keys[0]),
                  "scrambled":operator(operator(x,keys[0],True),keys[1],True),
                  "identity":x}
    scores={}
    for name,z in features.items():
        torch.manual_seed(693)
        m=nn.Sequential(nn.Linear(8,16),nn.Tanh(),nn.Linear(16,2))
        opt=torch.optim.AdamW(m.parameters(),lr=.01)
        for i in range(150):
            loss=F.cross_entropy(m(z[:192]),y[:192])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        scores[name]={"correct":int((m(z[192:]).argmax(-1)==y[192:]).sum()),"total":64}
    return {"scope":"two real frozen GLM expert cores, serial fixed random bridges, synthetic probe; not trained Vincent or language transfer",
            "source_records":records,"decoded_elements":sum(r["decoded_elements"] for r in records),
            "hashes_match_previous_receipt":True,"scores":scores,"weights_published":False}

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--native",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    emit(a.out,{"mode":"real_experts","production_acceptance":False,"result":real_experts(a.native)})
