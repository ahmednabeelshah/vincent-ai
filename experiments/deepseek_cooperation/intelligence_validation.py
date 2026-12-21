"""Bounded public CPU-only cooperation experiment, using random tiny native classes.
No downloads, checkpoint IO, evaluation registry, private data or native authorizations.
"""
import copy
import hashlib
import json
import math
import resource
import statistics
import time
import torch
from torch.nn import functional as F
from experiments.deepseek_cooperation.engine import CooperativeMoELayer
from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, CHECKPOINT_SCHEMA

SEEDS = (11, 29, 47, 83, 101)
PRE_STEPS = 160
STEPS = 240
BATCH = 32
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def groups():
    # Group commutative and reversed operands across both operation variants.
    pairs=[(a,b) for a in range(16) for b in range(a,16)]
    perm=torch.randperm(len(pairs),generator=torch.Generator().manual_seed(9091)).tolist()
    def expand(ix):
        return torch.tensor([v for i in ix for v in ([pairs[i][0]*16+pairs[i][1]] if pairs[i][0]==pairs[i][1] else [pairs[i][0]*16+pairs[i][1],pairs[i][1]*16+pairs[i][0]])])
    return expand(perm[:84]),expand(perm[84:110]),expand(perm[110:])

def panel(g, retention=False):
    a, b = g // 16, g % 16
    x = torch.stack((a, b+16, torch.full_like(a, 48)), -1)
    if retention:
        x[:,2] = 49
        return x, a+32
    y = x.clone()
    y[:,2] = 51
    return torch.cat((x,y)), torch.cat(((a+b)%16+32,(a-b)%16+32))

def create(seed):
    torch.manual_seed(seed)
    specs = [dict(repo=f"public-fixture/peer.{i}", revision="fixture", kind="matrix_proj",
                  in_dim=19+i, out_dim=23+i) for i in range(2)]
    m = VincentNativeLM(dict(schema=CHECKPOINT_SCHEMA,source_backbone=None,vocab_size=64,
        d_model=32,num_heads=4,kv_latent_dim=16,max_seq_len=8,layer_peer_specs=[specs],top_k=2))
    with torch.no_grad():
        for p in m.layers[0].peers:
            p.weight_q.copy_(torch.randint(-10,11,p.weight_q.shape,dtype=torch.int8))
            p.weight_scale.fill_(.05)
    return m

def loss(m,x,y):
    seq=torch.cat((x,y[:,None]),1)
    logits=m(seq)["logits"][:,2:]
    return F.cross_entropy(logits.reshape(-1,64),torch.stack((y,torch.full_like(y,50)),1).reshape(-1))

def train(m,d,seed,steps):
    x,y=d
    params=[p for p in m.parameters() if p.requires_grad]
    opt=torch.optim.AdamW(params,lr=.006,weight_decay=0.)
    gen=torch.Generator().manual_seed(seed)
    m.train()
    t=time.perf_counter(); c=time.process_time()
    for _ in range(steps):
        ix=torch.randint(len(x),(BATCH,),generator=gen)
        opt.zero_grad(set_to_none=True)
        v=loss(m,x[ix],y[ix])
        if not torch.isfinite(v): raise RuntimeError("nonfinite loss")
        v.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in params):
            raise RuntimeError("nonfinite gradient")
        torch.nn.utils.clip_grad_norm_(params, 1.)
        opt.step()
    return dict(steps=steps,trainable=sum(p.numel() for p in params),wall_s=time.perf_counter()-t,
                cpu_s=time.process_time()-c)

@torch.no_grad()
def evaluate(m,d,omit=None):
    m.eval()
    x,y=d
    # One full route-matched batch. No answer tokens enter first-pass logits.
    logits=m(x,omit_peer=omit)["logits"][:,-1]
    first=logits.argmax(-1)
    second=m(torch.cat((x,first[:,None]),1),omit_peer=omit)["logits"][:,-1].argmax(-1)
    correct=logits[:,32:48].argmax(-1)+32==y
    exact=(first==y)&(second==50)
    timings=[]
    for _ in range(5):
        t=time.perf_counter()
        f=m(x,omit_peer=omit)["logits"][:,-1].argmax(-1)
        m(torch.cat((x,f[:,None]),1),omit_peer=omit)
        timings.append((time.perf_counter()-t)*1000/len(x))
    return dict(reasoning=correct.float().mean().item(),exact=exact.float().mean().item(),
        reasoning_bits=correct.int().tolist(),exact_bits=exact.int().tolist(),
        ce=F.cross_entropy(logits,y).item(),latency_ms_per_example_batch=statistics.median(timings),
        process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

def gradient_cos(m,a,b):
    m.eval()
    params=[p for p in m.parameters() if p.requires_grad]
    def grad(d):
        gs=torch.autograd.grad(loss(m,*d),params,allow_unused=True)
        return torch.cat([(torch.zeros_like(p) if g is None else g).flatten() for g,p in zip(gs,params)])
    x,y=grad(a),grad(b)
    return float(F.cosine_similarity(x,y,dim=0)) if x.norm()>0 and y.norm()>0 else None

@torch.no_grad()
def calibration(m,d):
    e=m.layers[0].engine
    sums=[[] for _ in e.gates]
    hooks=[g.register_forward_pre_hook(lambda _,args,i=i:sums[i].append(args[1].square().mean().item()))
           for i,g in enumerate(e.gates)]
    m.eval()
    x,y=d
    m(x)
    m(torch.cat((x,y[:,None]),1))
    for h in hooks: h.remove()
    for i,values in enumerate(sums):
        if not values: raise RuntimeError("unobserved calibration route")
        e.random_reference_rms[i]=math.sqrt(statistics.mean(values))

def run(seed):
    tr,dv,te=groups()
    train_d,dev,test=panel(tr),panel(dv),panel(te)
    retention_train,retention_test=panel(tr,True),panel(te,True)
    parent=create(seed)
    pre=train(parent,retention_train,seed+1000,PRE_STEPS)
    parent.requires_grad_(False)
    parent.eval()
    before={k:v.clone() for k,v in parent.state_dict().items()}
    result=dict(seed=seed,pretrain=pre,arms={})
    arms=result["arms"]
    strongest=max(parent.peer_ids,key=lambda omit:evaluate(parent,dev,omit)["reasoning"])
    def score(m,omit=None):
        return dict(test=evaluate(m,test,omit),retention=evaluate(m,retention_test,omit))
    arms["native"]=score(parent)
    arms["single"]=dict(score(parent,strongest),omitted_peer=strongest,selection="dev only")
    for mode in ("self_only","full"):
        m=copy.deepcopy(parent)
        m.layers[0]=CooperativeMoELayer(m.layers[0],workspace=16,rank=8,gate_hidden=16,
                                        seed=seed+2000,mode=mode)
        fit=train(m,train_d,seed+3000,STEPS)
        m.eval()
        arms[mode]=dict(score(m),fit=fit,gradient_cosine=gradient_cos(m,train_d,retention_train))
        # Only original components, not overlay, must byte-match the parent.
        wrapper=m.layers[0]
        m.layers[0]=wrapper.layer
        assert all(torch.equal(v,before[k]) for k,v in m.state_dict().items())
        m.layers[0]=wrapper
        if mode=="full":
            calibration(m,train_d)
            for intervention in ("shuffled_example","random_message","random_independent"):
                wrapper.mode=intervention
                arms[intervention]=score(m)
            wrapper.mode="full"
    assert all(torch.equal(v,before[k]) for k,v in parent.state_dict().items())
    # Head-only diagnostic: same parent, identical task order/steps, different capacity.
    h=copy.deepcopy(parent)
    h.lm_head.requires_grad_(True)
    fit=train(h,train_d,seed+3000,STEPS)
    arms["head_only"]=dict(score(h),fit=fit,gradient_cosine=gradient_cos(h,train_d,retention_train))
    return result

def paired(rows,a,b,metric):
    # Resample independent operand-pair groups, not repeated seeds or task variants.
    delta=torch.tensor([r["arms"][a]["test"][metric+"_bits"] for r in rows],dtype=torch.float64)-torch.tensor(
           [r["arms"][b]["test"][metric+"_bits"] for r in rows],dtype=torch.float64)
    by_order=delta.reshape(len(rows),2,-1).mean((0,1))
    te=groups()[2]
    key=torch.minimum(te//16,te%16)*16+torch.maximum(te//16,te%16)
    d=torch.stack([by_order[key==g].mean() for g in key.unique()])
    gen=torch.Generator().manual_seed(20261221)
    sample=torch.randint(len(d),(10000,len(d)),generator=gen)
    means=d[sample].mean(1)
    return dict(delta=float(d.mean()),ci95=torch.quantile(means,torch.tensor([.025,.975],dtype=means.dtype)).tolist(),
                seed_deltas=delta.mean(1).tolist(),group_count=len(d), weighting="equal unordered operand groups")

def main():
    assert torch.version.cuda is None
    tr,dv,te=groups()
    def keys(t): return set((torch.minimum(t//16,t%16)*16+torch.maximum(t//16,t%16)).tolist())
    assert not (keys(tr)&keys(te) or keys(dv)&keys(te) or keys(tr)&keys(dv))
    rows=[]
    for seed in SEEDS:
        r=run(seed)
        rows.append(r)
        print("SEED_RESULT "+json.dumps(r,sort_keys=True),flush=True)
    comparisons={f"full_vs_{b}_{metric}":paired(rows,"full",b,metric)
                 for b in ("native","single","self_only","shuffled_example","random_independent","random_message","head_only")
                 for metric in ("reasoning","exact")}
    summary={a:{k:statistics.mean(r["arms"][a]["test"][k] for r in rows)
             for k in ("reasoning","exact","ce","latency_ms_per_example_batch")} for a in rows[0]["arms"]}
    for a in summary:
        summary[a]["retention_exact"]=statistics.mean(r["arms"][a]["retention"]["exact"] for r in rows)
    print("FINAL_RESULT "+json.dumps(dict(seeds=SEEDS,train_steps=STEPS,summary=summary,comparisons=comparisons,
          split_sha256=hashlib.sha256(bytes(torch.cat((tr,dv,te)).tolist())).hexdigest(),
          native_checkpoint=False,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True),flush=True)

if __name__=="__main__":
    main()
