"""Public-only bounded basic arithmetic learning and VRI evidence collection.

Labels are original decimal arithmetic; model answers exclusively unconstrained
greedy tokens. No actual V9B/617M state, external model, private panel or promotion.
A single operation and single digit output are deliberately the entire curriculum.
"""
from dataclasses import replace
import math
import time
from collections import defaultdict

import torch
from vincent.factory import ArchitectureCompiler, model_state_digest
from vincent.factory.contracts import ResourceBudget, assert_public_cpu_isolation, stable_digest, require, process_memory_stats
from vincent.factory.curriculum import CurriculumTask
from vincent.scientist.integrated_cycle import CompleteContextCodec
from vincent.scientist.clustered_stats import paired_question_cluster_inference
from vincent.factory.search import holm_bonferroni

SEEDS=(263019,263041)
WIDTH=32
BATCH=8
STEPS=96
POINTS=(0,24,48,72,96)
POS_PER_ARM=STEPS*BATCH*WIDTH
CAP=200_000
CONTROL={"style":"compact","optimizer":"adamw","lr":.004,"progressive":False}
ARMS={
    "verbose":dict(CONTROL,style="verbose"),
    "compact":CONTROL,
    "sgd":dict(CONTROL,optimizer="sgd",lr=.04),
    "progressive":dict(CONTROL,progressive=True),
}

def task(op,a,b,split,style):
    if op=="+":
        a,b=sorted((a,b))
    ans=a+b if op=="+" else a-b
    require(0<=ans<=9 and 0<=a<=9 and 0<=b<=9,"single digit curriculum")
    semantic=stable_digest(["foundation-single-digit-v1",op,a,b])
    prompt=f"{a}{op}{b}=" if style=="compact" else f"{'ADD' if op=='+' else 'SUB'} A={a} B={b}:"
    return CurriculumTask("arithmetic",split,0,1,.1,prompt,str(ans),"",stable_digest([semantic,split,style]),semantic)

def panels(op,style):
    require(op in ("+","-") and style in ("compact","verbose"),"unsupported task")
    rows=[(a,b) for a in range(10) for b in range(10)
          if (a<=b and a+b<=9 if op=="+" else a>=b)]
    ranked=sorted(rows,key=lambda x:stable_digest(["foundation-fixed-split-v1",op,*x]))
    # One training example for every target token: heldout questions still unseen.
    first=[]
    for answer in range(10):
        first.append(next((a,b) for a,b in ranked if (a+b if op=="+" else a-b)==answer))
    remaining=[x for x in ranked if x not in first]
    n_train=14 if op=="+" else 22
    n_dev=8 if op=="+" else 14
    train=first+remaining[:n_train-10]
    dev=remaining[n_train-10:n_train-10+n_dev]
    fresh=remaining[n_train-10+n_dev:]
    out={s:[task(op,a,b,s,style) for a,b in rows] for s,rows in
         (("train",train),("calibration",dev),("heldout",fresh))}
    flat=[t.semantic_id for ts in out.values() for t in ts]
    require(len(flat)==len(set(flat)) and len(fresh)>=8,"nonoverlap or panel size")
    return out

class FoundationCodec(CompleteContextCodec):
    def collate(self,tasks,*,max_seq_len=WIDTH,include_trace=False):
        x,y=super().collate(tasks,max_seq_len=max_seq_len,include_trace=include_trace)
        require(x.shape[1]<=max_seq_len and x.shape==y.shape,"context")
        n=max_seq_len-x.shape[1]
        return torch.nn.functional.pad(x,(0,n),value=self.PAD_ID),torch.nn.functional.pad(y,(0,n),value=-100)

@torch.inference_mode()
def evaluate(model,panel,codec):
    model.eval()
    exact=[]; first=[]; ended=[]; gold_prob=[]; eos_prob=[]; confidences=[]
    for t in panel:
        p=[codec.BOS_ID]+codec.encode_text(t.prompt.rstrip()+" ")
        target=codec.encode_text(t.answer)
        require(len(target)==1 and len(p)+2<=WIDTH,"single target and EOS")
        ids,labels=codec.encode_task(t,max_seq_len=WIDTH)
        require(ids==p+target+[codec.EOS_ID] and labels==[-100]*len(p)+target+[codec.EOS_ID],"label shift boundary")
        gt=model(torch.tensor([p+target]))["logits"][0]
        gold_prob.append(float(gt[len(p)-1].softmax(-1)[target[0]]))
        eos_prob.append(float(gt[len(p)].softmax(-1)[codec.EOS_ID]))
        gen, conf=model.generate_greedy(torch.tensor([p]),max_new_tokens=2,stop_token_id=codec.EOS_ID)
        seq=gen[0].tolist()
        first.append(bool(seq and seq[0]==target[0]))
        ended.append(bool(seq and seq[-1]==codec.EOS_ID))
        # No numeric fallback, answer restriction, logits masking or oracle decoding.
        exact.append(seq==target+[codec.EOS_ID])
        confidences.append(float(conf[0]))
    mean=lambda x:sum(x)/len(x)
    return {"n":len(panel),"exact":mean(exact),"first_token":mean(first),"eos":mean(ended),
            "gold_probability":mean(gold_prob),"teacher_forced_eos_probability":mean(eos_prob),
            "mean_first_confidence":mean(confidences),"rows":exact}

def train_arm(parent,config,op,seed):
    import copy
    start=time.monotonic()
    codec=FoundationCodec()
    data=panels(op,config["style"])
    require(config["optimizer"] in ("adamw","sgd") and .001<=config["lr"]<=.08,"optimizer grammar")
    model=copy.deepcopy(parent)
    pin=model_state_digest(parent)
    torch.manual_seed(seed)
    opt=(torch.optim.AdamW(model.parameters(),lr=config["lr"],weight_decay=.01,foreach=False)
         if config["optimizer"]=="adamw" else torch.optim.SGD(model.parameters(),lr=config["lr"],momentum=.9,weight_decay=.01,foreach=False))
    snapshots=[]; hist=[]; gradients=[]; positions=0; supervised=0
    def snapshot(step):
        snapshots.append({"step":step,"train":evaluate(model,data["train"],codec),
                          "development":evaluate(model,data["calibration"],codec),
                          "recent_loss":sum(hist[-24:])/min(len(hist),24) if hist else None})
    snapshot(0)
    easy=[t for t in data["train"] if int(t.answer)<=4]
    require(easy,"easy curriculum")
    for step in range(1,STEPS+1):
        model.train()
        pool=easy if config["progressive"] and step<=24 else data["train"]
        gen=torch.Generator().manual_seed(seed+1009*step)
        selected=[pool[i] for i in torch.randint(len(pool),(BATCH,),generator=gen).tolist()]
        x,y=codec.collate(selected,max_seq_len=WIDTH)
        require(tuple(x.shape)==(BATCH,WIDTH) and int((y[:,1:]!=-100).sum())==2*BATCH,"matched tensors and labels")
        positions+=x.numel();supervised+=int((y[:,1:]!=-100).sum())
        opt.zero_grad(set_to_none=True)
        loss=model(x,labels=y)["loss"]
        require(bool(torch.isfinite(loss)),"finite loss")
        loss.backward()
        if step in (1,24,48,96):
            group=defaultdict(float)
            for name,p in model.named_parameters():
                require(p.grad is not None and bool(torch.isfinite(p.grad).all()),"missing/nonfinite gradient")
                k=name.split(".")[0]
                group[k]+=float(p.grad.square().sum())
            gradients.append({"step":step,"l2_by_group":{k:math.sqrt(v) for k,v in sorted(group.items())}})
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,foreach=False)
        require(bool(torch.isfinite(norm)),"finite norm")
        opt.step()
        hist.append(float(loss))
        require(time.monotonic()-start<=90 and process_memory_stats()["peak_rss_bytes"]<=2048*(1<<20),"arm resource limit")
        if step in POINTS:
            snapshot(step)
    require(positions==POS_PER_ARM and model_state_digest(parent)==pin,"work and immutable parent")
    deltas=defaultdict(float)
    for (name,p),(pn,q) in zip(model.named_parameters(),parent.named_parameters()):
        require(name==pn,"parameter order")
        deltas[name.split(".")[0]]+=float((p.detach()-q.detach()).square().sum())
    optimizer_finite=all(bool(torch.isfinite(v).all()) for state in opt.state.values() for v in state.values() if isinstance(v,torch.Tensor))
    require(optimizer_finite,"finite optimizer state")
    clocks=[int(state["step"]) for state in opt.state.values() if "step" in state]
    if config["optimizer"]=="adamw":
        require(len(clocks)==len(list(model.parameters())) and set(clocks)=={STEPS},"AdamW clock")
    fresh=evaluate(model,data["heldout"],codec)
    return {"seed":seed,"config":config,"snapshots":snapshots,"fresh":fresh,
            "gradient_norms":gradients,"parameter_delta_l2":{k:math.sqrt(v) for k,v in sorted(deltas.items())},
            "optimizer_state_finite":optimizer_finite,"optimizer_state_tensors":sum(isinstance(v,torch.Tensor) for st in opt.state.values() for v in st.values()),
            "optimizer_clocks":sorted(set(clocks)),"positions":positions,"supervised_tokens":supervised,
            "loss_first":hist[0],"loss_last":hist[-1],"parent_digest":pin,
            "model_digest":model_state_digest(model),"wall_seconds":time.monotonic()-start,
            "peak_rss_bytes":process_memory_stats()["peak_rss_bytes"]}

def run_arms(op,arms,reference):
    begin=time.monotonic()
    assert_public_cpu_isolation()
    require(torch.get_num_threads()<=2 and len(arms)*len(SEEDS)*POS_PER_ARM<=CAP,"cycle resource cap")
    torch.use_deterministic_algorithms(True)
    compiler=ArchitectureCompiler()
    spec=replace(compiler.registry.get_template("vincent-factory-synthetic-tiny"),name="foundation-one-digit",max_seq_len=WIDTH)
    records={k:[] for k in arms};parents=[]
    for seed in SEEDS:
        parent,_=compiler.compile(spec,seed=seed)
        parents.append(evaluate(parent,panels(op,arms[reference]["style"])["heldout"],FoundationCodec()))
        for name,conf in arms.items():
            require(time.monotonic()-begin<180,"cycle wall limit")
            records[name].append(train_arm(parent,conf,op,seed))
    mean=lambda seq:sum(seq)/len(seq)
    metrics={name:{"train":mean([r["snapshots"][-1]["train"]["exact"] for r in rs]),
                   "development":mean([r["snapshots"][-1]["development"]["exact"] for r in rs]),
                   "fresh":mean([r["fresh"]["exact"] for r in rs]),
                   "fresh_first_token":mean([r["fresh"]["first_token"] for r in rs]),
                   "fresh_eos":mean([r["fresh"]["eos"] for r in rs])} for name,rs in records.items()}
    comparisons={}
    for name,rs in records.items():
        if name!=reference:
            comparisons[name]=paired_question_cluster_inference([r["fresh"]["rows"] for r in records[reference]],
                                                               [r["fresh"]["rows"] for r in rs]).to_dict()
    if comparisons:
        for v,p in zip(comparisons.values(),holm_bonferroni([v["two_sided_signflip_p"] for v in comparisons.values()])):
            v["holm_p"]=p
    return {"op":op,"arm_records":records,"metrics":metrics,"comparisons_vs_"+reference:comparisons,
            "parent_fresh_accuracy":mean([p["exact"] for p in parents]),
            "question_counts":{k:len(v) for k,v in panels(op,"compact").items()},
            "semantic_digests":{k:stable_digest([t.semantic_id for t in v]) for k,v in panels(op,"compact").items()},
            "parameter_count":sum(p.numel() for p in parent.parameters()),"seeds":list(SEEDS),
            "positions":sum(r["positions"] for rs in records.values() for r in rs),
            "supervised_tokens":sum(r["supervised_tokens"] for rs in records.values() for r in rs),
            "optimizer_updates":len(arms)*len(SEEDS)*STEPS,"wall_seconds":time.monotonic()-begin,
            "peak_rss_bytes":process_memory_stats()["peak_rss_bytes"],"actual_617m_training":False,
            "external_llm_api_used":False,"qualified_for_review":False,"auto_promoted":False}
