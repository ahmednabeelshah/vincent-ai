"""SGCA public CPU fixture. No checkpoint loader, persistence, external data or deployment."""
import copy, hashlib, json, math, resource, statistics, time
import torch
from torch import nn
from torch.nn import functional as F
from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, CHECKPOINT_SCHEMA
from experiments.deepseek_cooperation.engine import CooperativeMoELayer

SEEDS=(13,31,59,79,103)
DOMAINS=("arithmetic","logic","coding_trace")
D=24
RANK=12
BATCH=32
PARENT_STEPS=200
DONOR_STEPS=360
STEPS=240
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)

def groups():
    pairs=[(a,b) for a in range(16) for b in range(a,16)]
    p=torch.randperm(len(pairs),generator=torch.Generator().manual_seed(42108)).tolist()
    def expand(ids):
        return torch.tensor([16*a+b for i in ids for a,b in ([(pairs[i][0],pairs[i][1])] if pairs[i][0]==pairs[i][1] else [pairs[i],pairs[i][::-1]])])
    return expand(p[:84]),expand(p[84:110]),expand(p[110:])

def group_keys(g):
    return torch.minimum(g//16,g%16)*16+torch.maximum(g//16,g%16)

def panel(g, domain):
    a,b=g//16,g%16
    x=torch.stack((a,b+16,torch.full_like(a,48+domain)),1)
    y=((a+b)%4 if domain==0 else (a&b)%4 if domain==1 else (a^b)%4 if domain==2 else a%4)+32
    return x,y

def multi(g):
    v=[panel(g,k) for k in range(3)]
    return torch.cat([x for x,y in v]),torch.cat([y for x,y in v])

def take(data,ix):
    return data[0][ix],data[1][ix]

def create(seed):
    torch.manual_seed(seed)
    specs=[[dict(repo=f"sgca-fixture/l{l}.b{i}",revision="fixture",kind="matrix_proj",in_dim=17+i,out_dim=21+i) for i in range(3)] for l in range(2)]
    m=VincentNativeLM(dict(schema=CHECKPOINT_SCHEMA,source_backbone=None,vocab_size=64,d_model=D,num_heads=4,
        kv_latent_dim=12,max_seq_len=8,layer_peer_specs=specs,top_k=3))
    with torch.no_grad():
        for _,p in m.iter_peers():
            p.weight_q.copy_(torch.randint(-10,11,p.weight_q.shape,dtype=torch.int8))
            p.weight_scale.fill_(.05)
    return m

def logits(m,x):
    return m(x)["logits"][:,-1]

def task_loss(m,x,y):
    seq=torch.cat((x,y[:,None]),1)
    z=m(seq)["logits"][:,2:]
    return F.cross_entropy(z.reshape(-1,64),torch.stack((y,torch.full_like(y,55)),1).reshape(-1))

def params_of(m):
    p=[p for p in m.parameters() if p.requires_grad]
    assert p and all(isinstance(v,nn.Parameter) and v.is_leaf for v in p)
    return p

def train_plain(m,data,seed,steps):
    p=params_of(m)
    opt=torch.optim.AdamW(p,lr=.006,weight_decay=0)
    g=torch.Generator().manual_seed(seed)
    x,y=data
    m.train()
    c=time.process_time()
    for _ in range(steps):
        ix=torch.randint(len(x),(BATCH,),generator=g)
        opt.zero_grad(set_to_none=True)
        loss=task_loss(m,x[ix],y[ix])
        assert torch.isfinite(loss)
        loss.backward()
        assert all(v.grad is None or torch.isfinite(v.grad).all() for v in p)
        torch.nn.utils.clip_grad_norm_(p,1.)
        opt.step()
    m.eval()
    return dict(steps=steps,trainable=sum(v.numel() for v in p),cpu_s=time.process_time()-c)

@torch.no_grad()
def score(m,data):
    m.eval()
    x,y=data
    z=logits(m,x)
    first=z.argmax(-1)
    second=logits(m,torch.cat((x,first[:,None]),1)).argmax(-1)
    ok=z[:,32:36].argmax(-1)+32==y
    exact=(first==y)&(second==55)
    return dict(reasoning=ok.float().mean().item(),exact=exact.float().mean().item(),
        reasoning_bits=ok.int().tolist(),exact_bits=exact.int().tolist(),
        ce=F.cross_entropy(z,y).item())

def capture(m,x,layer):
    found=[]
    hook=m.layers[layer].register_forward_hook(lambda _,a,o:found.append(o[0][:,-1]))
    try:
        z=logits(m,x)
    finally:
        hook.remove()
    assert len(found)==1
    return found[0],z

def cka(a,b):
    a=a-a.mean(0); b=b-b.mean(0)
    den=(a.T@a).norm()*(b.T@b).norm()
    return float((a.T@b).square().sum()/den) if den>0 else None

@torch.no_grad()
def alignment(a,b):
    am,bm=a.mean(0),b.mean(0)
    u,s,vh=torch.linalg.svd((a-am).T@(b-bm),full_matrices=False)
    if s.max()<=0: raise ValueError("degenerate aligned probe")
    return am,bm,u@vh

def align(a,mapping):
    am,bm,r=mapping
    return (a-am)@r+bm

@torch.no_grad()
def patch(m,x,y,layer,target):
    def hook(_,args,out):
        h=out[0].clone()
        h[:,-1]=.5*h[:,-1]+.5*target
        return (h,*out[1:])
    h=m.layers[layer].register_forward_hook(hook)
    try:
        z=logits(m,x)
    finally:
        h.remove()
    return (z[:,32:36].argmax(-1)+32==y).int()

def ci_pair(delta,keys,seed=8123):
    # delta per example, or seed-averaged per example; equal weight to unordered groups.
    d=torch.stack([delta[keys==k].double().mean() for k in keys.unique()])
    g=torch.Generator().manual_seed(seed)
    reps=d[torch.randint(len(d),(5000,len(d)),generator=g)].mean(1)
    return dict(delta=float(d.mean()),ci95=torch.quantile(reps,torch.tensor([.025,.975],dtype=reps.dtype)).tolist(),groups=len(d))

class LowRankLinear(nn.Module):
    def __init__(self,base,seed):
        super().__init__()
        if not isinstance(base,nn.Linear) or base.in_features!=base.out_features:
            raise TypeError("only square FP32 linear supported")
        if base.weight.dtype!=torch.float32 or base.weight.requires_grad:
            raise ValueError("frozen FP32 parent required")
        self.base=base
        g=torch.Generator().manual_seed(seed)
        self.A=nn.Parameter(torch.randn(RANK,base.in_features,generator=g)*.02)
        self.B=nn.Parameter(torch.zeros(base.out_features,RANK))
    def forward(self,x):
        return self.base(x)+F.linear(F.linear(x,self.A),self.B)
    @torch.no_grad()
    def fold(self):
        out=copy.deepcopy(self.base)
        out.weight.copy_(self.base.weight+self.B@self.A)
        out.requires_grad_(False)
        return out

def candidate(parent,layer,seed):
    m=copy.deepcopy(parent)
    m.layers[layer].attn.o_proj=LowRankLinear(m.layers[layer].attn.o_proj,seed)
    return m

def fit_absorption(m,parent,layer,train,anchor,kl_anchor,target,seed,anchored=True,target_mask=None):
    x,y=train; ax,ay=anchor; kx,ky=kl_anchor
    p=params_of(m); opt=torch.optim.AdamW(p,lr=.006,weight_decay=0)
    g=torch.Generator().manual_seed(seed)
    ag=torch.Generator().manual_seed(seed+801)
    with torch.no_grad(): old=logits(parent,kx).softmax(-1)
    scales=[]; cosines=[]; c=time.process_time()
    for step in range(STEPS):
        ix=torch.randint(len(x),(BATCH,),generator=g)
        ai=torch.randint(len(ax),(BATCH,),generator=ag)
        ki=torch.randint(len(kx),(BATCH,),generator=ag)
        opt.zero_grad(set_to_none=True)
        loss=task_loss(m,x[ix],y[ix])
        mask=target_mask[ix] if target_mask is not None else torch.ones(len(ix),dtype=torch.bool)
        if target is not None and mask.any():
            h,_=capture(m,x[ix],layer)
            # Strength determined only by train anchor correctness, never held-out data.
            with torch.no_grad():
                ret=(logits(m,ax[ai]).argmax(-1)==ay[ai]).float().mean().item()
            scale=.35 if not anchored else .35*max(.1,min(1.,ret/.95))
            loss=loss+scale*F.mse_loss(h[mask],target[ix][mask])/(target[ix][mask].square().mean().clamp_min(.01))
            scales.append(scale)
        assert torch.isfinite(loss)
        tg=torch.autograd.grad(loss,p)
        if anchored:
            rloss=task_loss(m,ax[ai],ay[ai])+F.kl_div(logits(m,kx[ki]).log_softmax(-1),old[ki],reduction="batchmean")
            rg=torch.autograd.grad(rloss,p)
            dot=sum((a*b).sum() for a,b in zip(tg,rg))
            tn=sum(a.square().sum() for a in tg); rn=sum(b.square().sum() for b in rg)
            cosines.append(float(dot/(tn*rn).sqrt().clamp_min(1e-12)))
            # Asymmetric PCGrad: remove task component that conflicts with anchor gradient.
            coef=torch.minimum(dot,torch.zeros_like(dot))/rn.clamp_min(1e-12)
            grads=[a-coef*b+b for a,b in zip(tg,rg)]
        else:
            grads=list(tg)
        for v,grad in zip(p,grads):
            assert torch.isfinite(grad).all()
            v.grad=grad.detach()
        torch.nn.utils.clip_grad_norm_(p,1.)
        opt.step()
    m.eval()
    return dict(steps=STEPS,trainable=sum(v.numel() for v in p),cpu_s=time.process_time()-c,
        mean_absorption_strength=statistics.mean(scales) if scales else None,
        gradient_cosine=statistics.mean(cosines) if cosines else None,
        conflicting_steps=sum(v<0 for v in cosines),gradient_steps=len(cosines))

@torch.no_grad()
def verify_fold(m,parent,layer,data,ret):
    folded=copy.deepcopy(m)
    folded.layers[layer].attn.o_proj=folded.layers[layer].attn.o_proj.fold()
    assert not any(isinstance(v,LowRankLinear) for v in folded.modules())
    pstate=parent.state_dict(); fstate=folded.state_dict()
    # Parent int8 payloads/scales and every non-selected weight must be byte-exact.
    changed=f"layers.{layer}.attn.o_proj.weight"
    assert pstate.keys()==fstate.keys()
    untouched=all(torch.equal(pstate[k],fstate[k]) for k in pstate if k!=changed)
    assert untouched
    x=torch.cat((data[0],ret[0]),0)
    first=logits(m,x).argmax(-1)
    seq=torch.cat((x,first[:,None]),1)
    e=max(float((m(x)["logits"]-folded(x)["logits"]).abs().max()),float((m(seq)["logits"]-folded(seq)["logits"]).abs().max()))
    q=score(m,data); r=score(folded,data)
    qr=score(m,ret); rr=score(folded,ret)
    equal=all(q[k]==r[k] and qr[k]==rr[k] for k in ("reasoning_bits","exact_bits"))
    # Interleaved native/folded inference, single prompt, warmup & alternating order.
    def request(model):
        z=logits(model,x[:1]).argmax(-1)
        logits(model,torch.cat((x[:1],z[:,None]),1))
    for _ in range(10): request(parent);request(folded)
    timing=[[],[]]
    for rep in range(21):
        for i,model in ((0,parent),(1,folded)) if rep%2==0 else ((1,folded),(0,parent)):
            t=time.perf_counter()
            for _ in range(8): request(model)
            timing[i].append((time.perf_counter()-t)*1000/8)
    lat=[statistics.median(v) for v in timing]
    return folded,dict(max_abs_logit_error=e,all_answer_and_retention_bits_equal=equal,
        untouched_parent_tensors=untouched,native_ms=lat[0],folded_ms=lat[1],latency_ratio=lat[1]/lat[0],
        donor_modules_present=any(type(a)!=type(b) for a,b in zip(parent.modules(),folded.modules())),folded_parameter_count=sum(v.numel() for v in folded.parameters()),
        native_parameter_count=sum(v.numel() for v in parent.parameters()))

def run(seed):
    tr,dv,te=groups()
    train,dev,test=multi(tr),multi(dv),multi(te)
    rt,rv=panel(tr,3),panel(te,3)
    # Split retention anchor groups, so CE and KL anchors are distinct.
    tk=group_keys(tr); keys=tk.unique()
    ai=(tk[:,None]==keys[::2]).any(1); ki=~ai
    anchor=(rt[0][ai],rt[1][ai]); kl_anchor=(rt[0][ki],rt[1][ki])
    parent=create(seed)
    pre=train_plain(parent,rt,seed+100,PARENT_STEPS)
    parent.requires_grad_(False)
    frozen={k:v.clone() for k,v in parent.state_dict().items()}
    donors=[]; donor_fits=[]
    for k in range(3):
        d=copy.deepcopy(parent)
        # independently train ONLY the selected donor bank bridges/scale in both layers
        for layer in d.layers: layer.peers[k].requires_grad_(True)
        donor_fits.append(train_plain(d,panel(tr,k),seed+200+k,DONOR_STEPS))
        d.requires_grad_(False); donors.append(d)
    dev_oracles=[[score(d,panel(dv,k)) for k in range(3)] for d in donors]
    base_dev=[score(parent,panel(dv,k)) for k in range(3)]
    dk=group_keys(dv)
    specialists=[]
    for k in range(3):
        own=torch.tensor(dev_oracles[k][k]["reasoning_bits"],dtype=torch.float)
        controls=[torch.tensor(base_dev[k]["reasoning_bits"],dtype=torch.float)]+[torch.tensor(dev_oracles[j][k]["reasoning_bits"],dtype=torch.float) for j in range(3) if j!=k]
        cis=[ci_pair(own-v,dk) for v in controls]
        freq=panel(tr,k)[1].bincount(minlength=36)[32:36].argmax()+32
        majority=(panel(dv,k)[1]==freq).float().mean().item()
        qualified=all(v["delta"]>=.05 and v["ci95"][0]>0 for v in cis) and own.mean().item()>=majority+.05
        specialists.append(dict(qualified=qualified,paired=cis,majority_dev=majority))
    local=[]; targets={}
    with torch.no_grad():
        for l in range(2):
            for k in range(3):
                tx,ty=panel(tr,k); dx,dy=panel(dv,k)
                native,_=capture(parent,tx,l)
                native_dev,_=capture(parent,dx,l)
                donor,_=capture(donors[k],tx,l)
                dm=alignment(donor,native)
                aligned=align(donor,dm)
                dd,_=capture(donors[k],dx,l)
                real=align(dd,dm)
                other,_=capture(donors[(k+1)%3],tx,l)
                om=alignment(other,native)
                unrelated=align(other,om)
                od,_=capture(donors[(k+1)%3],dx,l)
                gen=torch.Generator().manual_seed(888+seed+l*7+k)
                random=aligned.mean(0)+torch.randn(aligned.shape,generator=gen)*aligned.std(0,unbiased=False)
                random_dev=aligned.mean(0)+torch.randn(real.shape,generator=gen)*aligned.std(0,unbiased=False)
                # Swap across distinct unordered groups, preserve same prompt position.
                order=torch.argsort(dk); off=len(order)//2
                perm=torch.empty_like(order);perm[order]=order.roll(off)
                assert (dk[perm]!=dk).all()
                interventions={"real":real,"shuffled":real[perm],"random":random_dev,"unrelated":align(od,om)}
                base=torch.tensor(base_dev[k]["reasoning_bits"],dtype=torch.float)
                bits={name:patch(parent,dx,dy,l,val).float() for name,val in interventions.items()}
                comparisons={name:ci_pair(bits["real"]-v,dk) for name,v in {"baseline":base,**{n:v for n,v in bits.items() if n!="real"}}.items()}
                passed=specialists[k]["qualified"] and all(v["delta"]>=.05 and v["ci95"][0]>0 for v in comparisons.values())
                local.append(dict(layer=l,domain=k,cka_train=cka(donor,native),cka_dev=cka(dd,native_dev),
                    compare=comparisons,passed=passed,bits={n:v.int().tolist() for n,v in bits.items()}))
                targets[l,k]={"real":aligned,"random":random,"unrelated":unrelated}
    # Global layer selected from DEV only, fixed for all paired candidate arms.
    chosen=max(range(2),key=lambda l:(sum(v["passed"] for v in local if v["layer"]==l),
          sum(v["compare"]["baseline"]["delta"] for v in local if v["layer"]==l),-l))
    passed_domains=[v["domain"] for v in local if v["layer"]==chosen and v["passed"]]
    # The actual SGCA arm accepts only causally qualified domains. An explicitly
    # exploratory ungated arm diagnoses failures; it cannot qualify or be promoted.
    def target(layer,kind): return torch.cat([targets[layer,k][kind] for k in range(3)])
    arms={}
    def evaluate(m):
        return dict(test=score(m,test),retention=score(m,rv),domains=[score(m,panel(te,k)) for k in range(3)])
    arms["native"]=evaluate(parent)
    coop=copy.deepcopy(parent)
    coop.layers[chosen]=CooperativeMoELayer(coop.layers[chosen],workspace=8,rank=4,gate_hidden=4,seed=seed+700,mode="full")
    f=train_plain(coop,train,seed+999,STEPS)
    arms["cooperation"]=dict(evaluate(coop),fit=f)
    for name,layer,kind,anchored in (
        ("no_anchor",chosen,"real",False),("sgca",chosen,"real",True),
        ("native_only",chosen,None,True),("random",chosen,"random",True),
        ("unrelated",chosen,"unrelated",True),("no_localization",0,"real",True),
        ("exploratory_ungated",chosen,"real",True)):
        m=candidate(parent,layer,seed+700)
        domains=(list(range(3)) if name=="exploratory_ungated" else [k for k in range(3) if specialists[k]["qualified"]] if name=="no_localization" else passed_domains)
        mask=torch.tensor([k in domains for k in range(3)]).repeat_interleave(len(tr))
        f=fit_absorption(m,parent,layer,train,anchor,kl_anchor,
                         target(layer,kind) if kind and domains else None,seed+999,anchored,target_mask=mask)
        folded,fold=verify_fold(m,parent,layer,test,rv)
        arms[name]=dict(evaluate(folded),fit=f,fold=fold,layer=layer,absorbed_domains=domains if kind else [])
    # Test evaluation for donor specialization, performed after all candidate selection/training.
    oracle_test=[[score(d,panel(te,k)) for k in range(3)] for d in donors]
    assert all(torch.equal(v,frozen[k]) for k,v in parent.state_dict().items())
    return dict(seed=seed,parent_fit=pre,donor_fits=donor_fits,dev_oracles=dev_oracles,
        test_oracles=oracle_test,specialists=specialists,localization=local,chosen_layer=chosen,
        passed_domains=passed_domains,arms=arms,parent_unchanged=True)

def compare(rows,a,b,metric):
    delta=torch.tensor([r["arms"][a]["test"][metric+"_bits"] for r in rows],dtype=torch.float)-torch.tensor([r["arms"][b]["test"][metric+"_bits"] for r in rows],dtype=torch.float)
    te=groups()[2]
    d=delta.reshape(len(rows),3,len(te)).mean((0,1))
    out=ci_pair(d,group_keys(te))
    out["seed_deltas"]=delta.mean(1).tolist()
    return out

def main():
    assert torch.version.cuda is None
    g=groups()
    sets=[set(group_keys(v).tolist()) for v in g]
    assert not any(sets[i]&sets[j] for i in range(3) for j in range(i))
    rows=[]
    for seed in SEEDS:
        r=run(seed);rows.append(r)
        print("SGCA_SEED "+json.dumps(r,sort_keys=True),flush=True)
    names=rows[0]["arms"]
    summary={a:{metric:statistics.mean(r["arms"][a]["test"][metric] for r in rows) for metric in ("reasoning","exact","ce")} for a in names}
    for a in names:
        summary[a]["retention"]=statistics.mean(r["arms"][a]["retention"]["exact"] for r in rows)
        summary[a]["domain_reasoning"]=[statistics.mean(r["arms"][a]["domains"][k]["reasoning"] for r in rows) for k in range(3)]
        if "fit" in rows[0]["arms"][a]:
            summary[a]["trainable"]=rows[0]["arms"][a]["fit"]["trainable"]
            summary[a]["mean_cpu_s"]=statistics.mean(r["arms"][a]["fit"]["cpu_s"] for r in rows)
    comps={b:{metric:compare(rows,"sgca",b,metric) for metric in ("reasoning","exact")} for b in names if b!="sgca"}
    sg=summary["sgca"]; base=summary["native"]
    fold=[r["arms"]["sgca"]["fold"] for r in rows]
    gates=dict(baseline_gain=comps["native"]["reasoning"]["delta"]>=.05 and comps["native"]["reasoning"]["ci95"][0]>0,
        strongest_control=all(comps[b]["reasoning"]["delta"]>=.03 and comps[b]["reasoning"]["ci95"][0]>0 for b in comps if b not in ("native","cooperation","exploratory_ungated")),
        retention=sg["retention"]>=.95*base["retention"] and base["retention"]>=.8,
        exact=sg["exact"]>=base["exact"]-.01,
        specialization=all(sum(r["specialists"][k]["qualified"] for r in rows)>=4 for k in range(3)),
        localization=sum(len(r["passed_domains"])==3 for r in rows)>=4 and max(sum(r["chosen_layer"]==l for r in rows) for l in range(2))>=4,
        donor_removal_fold=all(f["max_abs_logit_error"]<=2e-5 and f["all_answer_and_retention_bits_equal"] and f["untouched_parent_tensors"] and not f["donor_modules_present"] and f["folded_parameter_count"]==f["native_parameter_count"] for f in fold),
        latency=statistics.median(f["latency_ratio"] for f in fold)<=1.05,
        consistent_seeds=sum(v>0 for v in comps["native"]["reasoning"]["seed_deltas"])>=4,
        domain_floor=all(a-b>=.05 for a,b in zip(sg["domain_reasoning"],base["domain_reasoning"])))
    print("SGCA_FINAL "+json.dumps(dict(seeds=SEEDS,summary=summary,comparisons=comps,gates=gates,
        qualified=all(gates.values()),fold=fold,split_sha256=hashlib.sha256(bytes(torch.cat(g).tolist())).hexdigest(),
        group_sizes=[len(s) for s in sets],native_checkpoint=False,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True),flush=True)

if __name__=="__main__": main()
