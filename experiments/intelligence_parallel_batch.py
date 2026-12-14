"""Bounded parallel research: confirmation, real sampled experts, routing, coverage, quality.
No private checkpoint or public weight artifact; no production acceptance.
"""
import argparse, hashlib, itertools, json, math, random, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
import torch
from torch import nn
from torch.nn import functional as F
import intelligence_first_cpu_composition as comp

def sha(x): return hashlib.sha256(x).hexdigest()
def counts(m): return sum(p.numel() for p in m.parameters())
def emit(path,result):
    path.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print("PARALLEL_RESEARCH_RESULT",json.dumps(result,allow_nan=False))

class SmallFlat(nn.Module):
    def __init__(self):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(12,34),nn.SiLU(),nn.Linear(34,34),nn.SiLU(),nn.Linear(34,5))
    def forward(self,x):
        y=self.net(x);return y[:,:3],y[:,3:]

def confirmation():
    comp.HELD=((0,3),(3,0),(1,2),(2,1))
    comp.SEEN=tuple(p for p in itertools.product(range(4),repeat=2) if p not in comp.HELD)
    results=[]
    for seed in (31,32,33,34,35):
        parts,meta=comp.split(seed)
        x,y,aux=parts[0]
        gen=torch.Generator().manual_seed(seed+1)
        batches=[torch.randint(len(y),(64,),generator=gen) for _ in range(600)]
        metrics={}
        for name in ("large_flat","matched_flat","unshared","shared"):
            torch.manual_seed(seed+2)
            m={"large_flat":comp.Flat,"matched_flat":SmallFlat,
               "unshared":lambda:comp.Compose(False),"shared":lambda:comp.Compose(True)}[name]()
            opt=torch.optim.AdamW(m.parameters(),lr=.003)
            start=time.monotonic()
            for ids in batches:
                logits,_=m(x[ids]);loss=F.cross_entropy(logits,y[ids])
                opt.zero_grad(set_to_none=True);loss.backward()
                nn.utils.clip_grad_norm_(m.parameters(),2);opt.step()
            metrics[name]={"parameters":counts(m),"seconds":time.monotonic()-start,
                           "accuracy":[float(comp.evaluate(m,d)[0].float().mean()) for d in parts[1:]]}
        assert metrics["matched_flat"]["parameters"]>=metrics["unshared"]["parameters"]
        results.append({"seed":seed,"partitions":meta,"arms":metrics})
    means={a:[sum(r["arms"][a]["accuracy"][i] for r in results)/len(results) for i in range(3)] for a in results[0]["arms"]}
    gates={}
    for baseline in ("large_flat","matched_flat"):
        diff=[[a-b for a,b in zip(r["arms"]["unshared"]["accuracy"],r["arms"][baseline]["accuracy"])] for r in results]
        gates[baseline]={"deltas":diff,"pass":all(d[1]>=.03 and d[0]>=-.02 and d[2]>=-.02 for d in diff)}
    return {"scope":"fresh synthetic compositions; matched optimizer steps, not equal FLOPs","runs":results,"means":means,"gates":gates}

def evidence(native):
    folder=native/"vincent/neural_fusion"
    a=json.loads((folder/"ALL_PEER_CPU_LIVE_RECEIPT.json").read_text())
    r=a["report"];names=sorted({d["repo"] for d in r["details"]})
    assert a["conclusion"]=="success" and len(names)==r["peers"]==27
    assert r["reload_exact"] and r["parent_parity"] and not r["full_fusion"]
    assert all(d["gradient_norm"]>0 and d["logit_delta"]>0 for d in r["details"])
    assert set(names)=={d["repo"] for d in r["source_evidence"]}
    return a,names

def real_experts(native):
    sys.path.insert(0,str(native))
    from vincent.neural_fusion.real_glm_expansion import load_batch
    a,_=evidence(native)
    specs,tensors,records=load_batch()
    # Existing sampled expert hashes, now reused for a different serial-composition experiment.
    prior={(e["repo"],e["revision"]):e["source_hashes"] for e in a["report"]["source_evidence"]}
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

def routing(native):
    _,names=evidence(native)
    # Distinct synthetic operators associated with 27 registered identities.
    # Router learns encoded operation identity, not natural-language intent.
    g=torch.Generator().manual_seed(512)
    bank=torch.randn(27,8,8,generator=g)/math.sqrt(8)
    code=torch.eye(27)
    pairs=[(a,b) for a in range(27) for b in range(27)]
    held=[p for p in pairs if (p[0]+3*p[1])%5==0]
    train=[p for p in pairs if p not in held]
    assert len(set(train)&set(held))==0 and len(train)+len(held)==729
    def data(pairs):
        ids=torch.tensor(pairs)
        x=torch.cat((code[ids[:,0]],code[ids[:,1]]),dim=-1)
        return x,ids
    x,y=data(train);hx,hy=data(held)
    torch.manual_seed(10)
    m=nn.Sequential(nn.Linear(54,96),nn.SiLU(),nn.Linear(96,54))
    opt=torch.optim.AdamW(m.parameters(),lr=.01)
    for _ in range(200):
        p=m(x).reshape(-1,2,27)
        loss=F.cross_entropy(p.flatten(0,1),y.flatten())
        opt.zero_grad(set_to_none=True);loss.backward();opt.step()
    with torch.no_grad():
        pred=m(hx).reshape(-1,2,27).argmax(-1)
        states=torch.randn(len(held),8,generator=g)
        def exec_pair(ids):
            v=torch.bmm(bank[ids[:,0]],states[:,:,None])
            return torch.bmm(bank[ids[:,1]],v).squeeze(-1)
        exact=torch.isclose(exec_pair(pred),exec_pair(hy),atol=1e-6,rtol=1e-6).all(-1)
        reversed_match=torch.isclose(exec_pair(hy.flip(-1)),exec_pair(hy),atol=1e-6,rtol=1e-6).all(-1)
    return {"scope":"synthetic operator bank, explicitly encoded routes, not LLM intent or actual source weights",
            "registered_identities":len(names),"possible_pairs":729,"train_pairs":len(train),"held_pairs":len(held),
            "route_exact":int((pred==hy).all(-1).sum()),"computation_exact":int(exact.sum()),
            "reversed_order_exact":int(reversed_match.sum()),"parameters":counts(m)}

def coverage(native):
    a,names=evidence(native);r=a["report"]
    return {"scope":"reconciled existing real-source evidence, no new weight acquisition",
            "source_run":a["run_id"],"registered_identities":names,"sampled_peers":len(names),
            "verified_blocks":r["blocks_verified"],"decoded_elements":r["decoded_elements"],
            "exact_reload":r["reload_exact"],"full_fusion":False,"quality_accepted":False}

def benchmark(native):
    folder=native/"vincent/neural_fusion"
    v7=json.loads((folder/"V7_PAIRED_QUALITY_LIVE_RECEIPT.json").read_text())
    v10=json.loads((folder/"V10_EVALUATION_SLOT2_RETRY_LIVE_RECEIPT.json").read_text())
    o=v7["provider"]["report"]["overall"];t=v10["terminal_observation"]
    assert not t["full_evaluation_complete"] and not t["quality_accepted"]
    return {"scope":"existing native evaluation evidence, not fresh frontier comparison",
            "v7_paired":o,"v10_training_steps":v10["training_steps"],"v10_evaluation_records":v10["prior_evaluation_records"],
            "gpu_failure":t["provider_code"],"a10g_node_limit_at_observation":t["configured_a10g_node_limit"],
            "frontier_comparison_available":False,"reason":"private V10 incomplete; no matched independent leading-model outputs",
            "quality_accepted":False}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--mode",choices=["confirmation","real_experts","routing","coverage","benchmark"],required=True)
    p.add_argument("--native",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    torch.set_num_threads(2);torch.use_deterministic_algorithms(True)
    functions={"confirmation":lambda:confirmation(),"real_experts":lambda:real_experts(a.native),
               "routing":lambda:routing(a.native),"coverage":lambda:coverage(a.native),
               "benchmark":lambda:benchmark(a.native)}
    emit(a.out,{"mode":a.mode,"production_acceptance":False,"result":functions[a.mode]()})
if __name__=="__main__":main()
