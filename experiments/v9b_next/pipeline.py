"""End-to-end local fixture timing. Reuse identical prompt batches across frozen readouts."""
from time import perf_counter
START=perf_counter()
from .common import check, save, frozen, digest, SEEDS, cpu, sha
from .panels import prompt, panels
from .features import ARMS, extract, schedule, hash_tensor, train_arm
from .performance import peak, measure, train_rows, decision
from .crossover import trial
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from collections import OrderedDict
import torch
import torch.nn.functional as F
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy

class SharedPass:
    """An in-call read-only view for the existing batch_greedy interface.
    Key on every byte in the padded input and its shape. Never splice trajectories.
    """
    def __init__(self,model,limit):
        check(type(limit) is int and 0<=limit<=64*1024**2,"byte cap")
        self.base=model
        self.max_seq_len=model.max_seq_len
        self.parameters=model.parameters
        self.limit=limit
        self.cache=OrderedDict()
        self.used=self.hits=self.calls=self.peak=0
        self.weight=None

    def eval(self):
        check(not self.base.training,"evaluation mode")
        return self

    def __call__(self,x):
        check(x.dtype==torch.long and x.device.type=="cpu" and x.ndim==2 and x.is_contiguous(),
              "CPU batch format")
        self.calls+=1
        key=(tuple(x.shape),x.numpy().tobytes()) if self.limit else None
        if key in self.cache:
            self.hits+=1
            h,_=self.cache[key]
        else:
            h=self.base.embed(x)
            for layer in self.base.layers:
                h,_,_=layer(h,omit_peer=None)
            h=self.base.final_norm(h)
            size=h.numel()*h.element_size()+x.numel()*x.element_size()
            if size<=self.limit:
                while self.used+size>self.limit:
                    _,(_,freed)=self.cache.popitem(last=False)
                    self.used-=freed
                self.cache[key]=(h,size)
                self.used+=size
                self.peak=max(self.peak,self.used)
        return {"logits":F.linear(h,self.weight)}

@torch.inference_mode()
def decode(model,tok,heads,questions,budget,limit=64):
    before=frozen(model)
    check(len(questions)>0 and not any(m._forward_hooks or m._forward_pre_hooks for m in model.modules()),
          "instrumentation invalidates reuse")
    check(model.lm_head.bias is None and all(w.shape==model.lm_head.weight.shape and
          w.device.type=="cpu" and w.dtype==torch.float32 and not w.requires_grad for w in heads),
          "unsupported head")
    runner=SharedPass(model,budget)
    results=[]
    for weight in heads:
        runner.weight=weight
        rows=batch_greedy(runner,tok,questions,batch_size=4,max_new_tokens=limit)
        results.append(digest(rows))
    check(before==frozen(model),"model changed")
    return results,dict(hits=runner.hits,calls=runner.calls,peak_payload=runner.peak)

def once(model,tok,sets,questions,seed,workers,budget):
    t=perf_counter()
    before=frozen(model)
    data=tuple(extract(model,tok,rows,False) for rows in sets)
    plan=schedule(*data,seed)
    parent=model.lm_head.weight.detach()
    def task(mode):
        check(torch.get_num_threads()==1,"nested BLAS")
        return train_arm(mode,parent,*data,plan)
    t1=perf_counter()
    if workers>1:
        with ThreadPoolExecutor(workers) as pool:
            outcomes=list(pool.map(task,ARMS))
    else:
        outcomes=list(map(task,ARMS))
    t2=perf_counter()
    outputs,cache=decode(model,tok,[parent]+[w for _,w in outcomes],questions,budget)
    check(before==frozen(model),"mutation")
    end=perf_counter()
    return dict(proof=digest([[x for x,_ in outcomes],outputs]),outputs=outputs,
                extract=t1-t,training=t2-t1,decode=end-t2,total=end-t,cache=cache)

def run():
    cap=cpu()
    from test_native import fixture
    model,tok=fixture(torch,127)
    sets=train_rows(tok)
    questions=[prompt(r) for r in panels()["B"][::4]]
    check(len(questions)==16,"one prompt per group")
    setup=perf_counter()-START
    ref=digest(batch_greedy(model,tok,questions,batch_size=4,max_new_tokens=64))
    configs={"serial":(1,0),"workers":(min(cap,3),0),"shared":(min(cap,3),16*1024**2)}
    samples={k:[] for k in configs}
    for j,seed in enumerate(SEEDS):
        names=list(configs)
        for name in names[j:]+names[:j]:
            r=once(model,tok,sets,questions,seed,*configs[name])
            check(r["outputs"][0]==ref,"native parent token mismatch")
            samples[name].append(r)
            print(seed,name,round(r["total"],4),r["cache"],flush=True)
    summary={}
    for name,records in samples.items():
        times=[r["total"] for r in records]
        baseline=[r["total"] for r in samples["serial"]]
        same=all(a["proof"]==b["proof"] for a,b in zip(records,samples["serial"]))
        summary[name]=decision(same,median(baseline),median(times),setup+sum(baseline),setup+sum(times))
    return dict(startup=setup,elapsed=perf_counter()-START,peak_kib=peak(),batch=4,token_cap=64,
                questions=16,seeds=SEEDS,summary=summary,trials=samples,scope="R3 fixture only",
                promotion=False,native_v9b=False)

if __name__=="__main__":
    result=run()
    save("pipeline.json",result)
    print(result["summary"])
