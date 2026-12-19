"""Forward-only counterfactual tests. Last-position interventions never see target labels."""
from .common import BASE, SEEDS, INV, check, cpu, catalog, frozen, save, digest
from .panels import prompt, panels, screen
from contextlib import contextmanager, ExitStack
from collections import defaultdict
from time import perf_counter
import numpy as np
import torch
from attribution import resolve
from vincent.neural_fusion.vincent_native.tokenizer import align_embedding_spaces_procrustes

@contextmanager
def listen(hooks):
    with ExitStack() as stack:
        for module, fn in hooks:
            handle=module.register_forward_hook(fn)
            stack.callback(handle.remove)
        yield

def encode(rows,tok,limit,mode="both"):
    seq=[tok.encode(tok.render_chat([dict(role="user", content=prompt(row,mode))],
                                   add_generation_prompt=True)) for row in rows]
    lens=torch.tensor(list(map(len,seq)))
    check(int(lens.max())<limit and int(lens.min())>4,"context")
    return torch.tensor([s+[tok.pad_token_id]*(int(lens.max())-len(s)) for s in seq]),lens-1

def at(x,last):
    return x[torch.arange(len(last)),last]

def transplant(last,flip):
    def patch(module,args,out):
        copy=out.clone()
        donors=torch.arange(len(last)) ^ flip
        copy[torch.arange(len(last)),last]=at(out,last)[donors]
        return copy
    return patch

def forward(model,tokens,last,mode=None):
    hooks=[]
    middle=[]
    def capture(m,args,out):
        middle.append(at(out[0],last))
    def change(m,args,z):
        return z*.5 if mode=="flatter" else z.roll(1,-1)
    hooks.append((model.layers[-2],capture))
    if mode:
        check(mode in ("flatter","permuted"),"unknown router arm")
        hooks.extend((layer.router,change) for layer in model.layers)
    with listen(hooks):
        out=model(tokens)
    return at(out["logits"],last),at(out["hidden"],last),middle[0]

def capture_all(model,tokens,last,mods):
    values={}; gates={}
    def keep(name):
        def capture(m,args,z):
            values[name]=at(z,last)
        return capture
    def observe(layer):
        def capture(m,args,z):
            z=at(z,last)
            if layer.num_peers==1:
                weights=z.sigmoid()
            else:
                weights=z.softmax(-1)
                if layer.top_k<layer.num_peers:
                    t,i=weights.topk(layer.top_k)
                    weights=torch.zeros_like(weights).scatter_(-1,i,t)
                    weights=weights/weights.sum(-1,keepdim=True).clamp_min(1e-8)
            gates.update(zip(layer.peer_ids,weights.T))
        return capture
    hooks=[(m,keep(k)) for k,m in mods.items()]
    hooks.extend((layer.router,observe(layer)) for layer in model.layers)
    with listen(hooks):
        z=at(model(tokens)["logits"],last)
    return z,values,gates

def path_effects(model,mods,info,x,last,rows,digits,guard):
    z,states,gates=capture_all(model,x,last,mods)
    check(len(rows)%4==0 and all(len({r["group"] for r in rows[i:i+4]})==1 for i in range(0,len(rows),4)),
          "misaligned donors")
    def margin(logits):
        good=torch.tensor([digits[int(r["answer"])] for r in rows])
        alt=torch.tensor([digits[int(r["contrast"])] for r in rows])
        idx=torch.arange(len(rows))
        return logits[idx,good]-logits[idx,alt]
    ref=margin(z)
    result={}
    for key,module in mods.items():
        guard()
        repo,gain=info[key]
        w=gates[repo]
        check(key in states or (w==0).all().item(),"missing active hook")
        h=states.get(key,torch.zeros(len(w),model.d_model))
        effects=[]
        for flip in (2,1):  # other fact, then other distractor
            with listen([(module,transplant(last,flip))]):
                changed=at(model(x)["logits"],last)
            effects.append(ref-margin(changed))
        # Positive means the intact activation favors the factual digit over its foil.
        signal=effects[0]-effects[1]
        result[key]=[float(w.mean()),float((w>0).float().mean()),
                     float((h.norm(dim=1)*w*abs(gain)).mean()),float(effects[0].mean()),
                     float(effects[1].mean()),float(signal.mean()),float(signal.abs().mean())]
    check(torch.equal(z,at(model(x)["logits"],last)), "hook restoration")
    return result

def identifiers(model,mods):
    locations={p["id"]:(p["repo"],1.) for p in INV["sources"]}
    for b in INV["blocks"]:
        bank=mods[b["peer"]]
        index=next(i for i,m in enumerate(bank.blocks) if m is mods[b["id"]])
        locations[b["id"]]=(b["repo"],float(bank.gains[index]))
    return locations

def group_scores(hit):
    return hit.reshape(16,2,2).all(1).astype(float).mean(1)

def compare(observations):
    controls={"flatter":["parent","permuted"],"aligned":["parent","anchor_shuffle"],
              "retrieve":["parent","wrong"],"centered":["parent","digit_only"]}
    rng=np.random.default_rng(271828)
    draws=rng.integers(0,4,(10000,4,4))
    result={}
    for arm,against in controls.items():
        metrics={}; losses=0
        for split,seed_scores in observations.items():
            losses+=sum(int((r["parent"]&~r[arm]).sum()) for r in seed_scores)
            for control in against:
                delta=np.mean([group_scores(r[arm])-group_scores(r[control]) for r in seed_scores],0).reshape(4,4)
                boot=delta[np.arange(4)[None,:,None],draws].mean(axis=(1,2))
                lo=float(np.quantile(boot,.05/16,method="lower"))
                metrics[split+"-"+control]=dict(gain=float(delta.mean()),lower=lo,
                    passes=bool(lo>0 and (control!="parent" or (delta.mean()>=.05 and min(delta.mean(1))>=0))))
        passed=all(d["passes"] for d in metrics.values()) and losses==0
        result[arm]=dict(comparisons=metrics,lost=losses,screen_passed=passed,eligible_for_training=False)
    return result

@torch.inference_mode()
def experiment(model,tok,banks,guard):
    """Model is supplied and must already be frozen. Changes are scoped to hooks or local tensors."""
    before=frozen(model)
    mods,ids=resolve(model)
    info=identifiers(model,mods)
    digits=[tok.encode(str(n)) for n in range(10)]
    check(all(len(seq)==1 for seq in digits),"single-digit contract")
    digits=[s[0] for s in digits]
    check(len(set(digits))==10,"digit alias")
    def parts(rows):
        for i in range(0,len(rows),16):
            guard()
            yield rows[i:i+16]
    cal=[forward(model,*encode(rows,tok,model.max_seq_len)) for rows in parts(banks["cal"])]
    scores,h,middle=[torch.cat(list(z)) for z in zip(*cal)]
    aligned,_=align_embedding_spaces_procrustes(middle,h)
    wrong,_=align_embedding_spaces_procrustes(middle,h.roll(5,0))
    prior=scores.mean(0)
    paths={}; verdict={}; trace={}
    for split in ("A","B"):
        effects=defaultdict(list); outputs=defaultdict(list); ranks=[]
        for rows in parts(banks[split]):
            x,last=encode(rows,tok,model.max_seq_len)
            base,h,mid=forward(model,x,last)
            arms={"parent":base,"aligned":model.lm_head((h+mid@aligned)*.5),
                  "anchor_shuffle":model.lm_head((h+mid@wrong)*.5),"centered":base-prior}
            for name in ("flatter","permuted"):
                arms[name]=forward(model,x,last,name)[0]
            lengths=[]
            for name in ("retrieve","wrong"):
                tx,pos=encode(rows,tok,model.max_seq_len,name)
                lengths.append(pos)
                arms[name]=forward(model,tx,pos)[0]
            check(torch.equal(*lengths),"retrieval length mismatch")
            gold=torch.tensor([digits[int(r["answer"])] for r in rows])
            for name,logits in arms.items():
                check(torch.isfinite(logits).all().item(),"nonfinite")
                outputs[name].extend((logits.argmax(1)==gold).tolist())
            pred=torch.tensor(digits)[base[:,digits].argmax(1)]
            outputs["digit_only"].extend((pred==gold).tolist())
            ranks.extend(((base>base.gather(1,gold[:,None])).sum(1)+1).tolist())
            for k,v in path_effects(model,mods,info,x,last,rows,digits,guard).items():
                effects[k].append(v)
        paths[split]={k:np.mean(values,axis=0).tolist() for k,values in effects.items()}
        verdict[split]={k:np.array(v,dtype=bool) for k,v in outputs.items()}
        trace[split]=dict(mean_gold_rank=float(np.mean(ranks)),
                 counts={k:dict(correct=int(v.sum()),paired=int(group_scores(v).sum()*2),
                                grade_hash=digest(v.tolist())) for k,v in verdict[split].items()})
    check(frozen(model)==before and resolve(model)[1]==ids,"parent restoration failed")
    return paths,verdict,trace

def run():
    from test_native import fixture
    start=perf_counter()
    def guard():
        if perf_counter()-start>480:
            raise TimeoutError("No partial results")
    banks=panels()
    audit=screen(banks)
    effects=defaultdict(list)
    grades={"A":[],"B":[]}; outcomes={}
    for seed in SEEDS:
        paths,v,t=experiment(*fixture(torch,seed),banks,guard)
        for split in grades:
            grades[split].append(v[split])
            for k,row in paths[split].items():
                effects[k].append(row)
        outcomes[seed]=t
    check(len(effects)==83 and all(len(v)==6 for v in effects.values()), "coverage")
    columns=["router_weight","route_fraction","weighted_norm","fact_delta","noise_delta",
             "contrast","abs_contrast"]
    matrix={}
    for key,v in effects.items():
        a=np.array(v)
        matrix[key]=dict(zip(columns,a.mean(0).tolist()))
        matrix[key]["contrast_by_seed_AB"]=a[:,5].tolist()
    return dict(source=BASE,artifact="existing_R3_random_fixture",native_V9B=False,
                promotion=False,catalog=catalog(),screen=audit,nodes=matrix,
                paired_screen=compare(grades),results=outcomes,seconds=perf_counter()-start,
                weights_restored=True,intervention_forwards=len(effects)*2*4*2*len(SEEDS))

if __name__=="__main__":
    cpu()
    report=run()
    save("communication.json",report)
    print("Fixture only",report["intervention_forwards"], report["seconds"],
          {k:v["screen_passed"] for k,v in report["paired_screen"].items()})
