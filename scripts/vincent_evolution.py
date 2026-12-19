"""Bounded public neural-science experiments: never uses native/private Vincent data."""
from __future__ import annotations
import base64
import hashlib
import io
import json
import math
import time
from dataclasses import asdict, dataclass, replace

import numpy as np

DOMAINS = ("addition", "comparison", "toy-pnl", "multi-step", "retrieval", "logic")
WIDTHS = (64, 96, 128, 192)
LEGACY_WIDTHS = (32,)+WIDTHS
DIM = len(DOMAINS) + 3 * 5
SPLITS = {"train": (30, 1499), "dev": (1600, 2199),
          "test": (2300, 2899), "retention": (3000, 3599)}
MUTATIONS = ("continue", "rank", "rate", "widen", "deepen", "activation", "features", "curriculum")
BASE_STEPS = 6000
TRIAL_STEPS = 12000
TRAIN_PAIRS = 65536
EVAL_PAIRS = 4096
BATCH = 512


@dataclass(frozen=True)
class Spec:
    width: int = 64
    depth: int = 1
    activation: str = "tanh"
    features: str = "both"
    lr: float = 0.001
    rank: float = .35

    def validate(self):
        if (self.width not in LEGACY_WIDTHS or self.depth not in (1, 2)
                or self.activation not in ("tanh", "relu", "silu")
                or self.features not in ("both", "raw", "digits")
                or self.lr not in (.0003, .001, .002)
                or self.rank not in (0., .35, .8, 1.5)):
            raise ValueError("unreviewed operator configuration")
        return self


def stable_seed(*values):
    return int(hashlib.sha256(":".join(map(str, values)).encode()).hexdigest()[:16], 16)


def datasets(seed, split, n):
    """Positive/negative pairs; split by disjoint underlying operand ranges."""
    lo, hi = SPLITS[split]
    r = np.random.default_rng(stable_seed(seed, split))
    d = np.arange(n) % len(DOMAINS)
    r.shuffle(d)
    a = r.integers(lo, hi + 1, n)
    b = r.integers(2, 80, n)
    k = r.integers(2, 30, n)
    p = np.empty((n, 3), np.int64)
    q = np.empty_like(p)
    def put(i, pcols, qcols):
        ix = d == i
        p[ix] = np.stack(pcols, -1)[ix]
        q[ix] = np.stack(qcols, -1)[ix]
    put(0, (a, b, a+b-k), (a, b, a+b+k))
    put(1, (a+k, a, b), (a, a+k, b))
    put(2, (a, a+b+k, b), (a, a+b-k, b))
    put(3, (a, b, a-b+k), (a, b, a-b-k))
    # Retrieval: is query equal to the selected first token?
    put(4, (a, a+b, a), (a, a+b, a+b))
    # Boolean compositional parity: exactly one of two integer parity predicates.
    u = (a//2)*2
    v = (b//2)*2
    put(5, (u, v+1, a), (u, v, a))
    # Alternate orientations for the logic truth condition, avoid one-feature shortcut.
    swap = (d == 5) & (r.integers(0, 2, n) == 1)
    p[swap, 0] += 1
    p[swap, 1] -= 1
    q[swap, 0] += 1
    q[swap, 1] += 1
    def truth(x):
        c,e,f=x.T
        return np.select([d==i for i in range(6)],
                         [c+e>f,c>e,e-c-f>0,c-e<f,c==f,((c%2)^(e%2))==1])
    assert np.all(truth(p)) and not np.any(truth(q))
    return d, np.clip(p, -9999, 9999), np.clip(q, -9999, 9999)


def encode(d, v, spec):
    # Raw input and positional digits, not symbolic answer features.
    raw = (v / 4096.).astype(np.float32)[..., None]
    digits = np.stack([(np.abs(v)//10**i % 10)/9. for i in (0,1,2,3)], -1).astype(np.float32)
    if spec.features == "raw": digits[:] = 0
    if spec.features == "digits": raw[:] = 0
    return np.concatenate((np.eye(len(DOMAINS),dtype=np.float32)[d],
                           np.concatenate((raw,digits),-1).reshape(len(d),-1)),1)


def sigmoid(x):
    return 1/(1+np.exp(-np.clip(x, -40, 40)))


class Model:
    def __init__(self, spec, seed):
        self.spec = spec.validate()
        r = np.random.default_rng(seed)
        dims = [DIM]+[spec.width]*spec.depth+[1]
        self.params = []
        for a,b in zip(dims,dims[1:]):
            self.params += [(r.standard_normal((a,b))*math.sqrt(2/(a+b))).astype(np.float32),
                            np.zeros(b,np.float32)]
        self.m = [np.zeros_like(x) for x in self.params]
        self.v = [np.zeros_like(x) for x in self.params]
        self.step = 0

    def forward(self,x):
        cache=[]
        for w,b in zip(self.params[::2],self.params[1::2]):
            z=x@w+b
            cache.append((x,z))
            if len(cache)*2==len(self.params): x=z
            elif self.spec.activation=="tanh": x=np.tanh(z)
            elif self.spec.activation=="relu": x=np.maximum(z,0)
            else: x=z*sigmoid(z)
        return x[:,0],cache

    def update(self,x, y, n):
        z,cache=self.forward(x)
        grad=sigmoid(z)-y
        # BCE + counterfactual ranking loss, normalized by example count.
        rank=self.spec.rank*sigmoid(1-z[:n]+z[n:])
        grad[:n]-=rank
        grad[n:]+=rank
        g=grad[:,None]/len(y)
        grads=[]
        for i in reversed(range(len(cache))):
            a,pre=cache[i]
            if i!=len(cache)-1:
                if self.spec.activation=="tanh": g*=1-np.tanh(pre)**2
                elif self.spec.activation=="relu": g*=pre>0
                else:
                    s=sigmoid(pre); g*=s*(1+pre*(1-s))
            grads[0:0]=[a.T@g,g.sum(0)]
            g=g@self.params[2*i].T
        self.step+=1
        for p,m,v,g in zip(self.params,self.m,self.v,grads):
            g=np.clip(g,-5,5)
            m*=.9; m+=.1*g
            v*=.999; v+=.001*g*g
            p-=self.spec.lr*(m/(1-.9**self.step))/(np.sqrt(v/(1-.999**self.step))+1e-8)

    def clone(self,spec,seed):
        other=Model(spec,seed)
        compatible=(self.spec.width,self.spec.depth,self.spec.activation,self.spec.features)==(
            spec.width,spec.depth,spec.activation,spec.features)
        if compatible:
            other.params=[x.copy() for x in self.params]
            other.m=[x.copy() for x in self.m]
            other.v=[x.copy() for x in self.v]
            other.step=self.step
        return other,compatible

    def pack(self):
        mem=io.BytesIO()
        np.savez_compressed(mem,step=np.array(self.step,dtype=np.int64),
                            **{f"{key}{i}":a for key,arr in
                               (("p",self.params),("m",self.m),("v",self.v)) for i,a in enumerate(arr)})
        raw=mem.getvalue()
        return {"spec":asdict(self.spec),"sha256":hashlib.sha256(raw).hexdigest(),
                "weights":base64.b64encode(raw).decode(),"step":self.step,
                "parameters":sum(p.size for p in self.params)}

    @staticmethod
    def unpack(blob):
        model=Model(Spec(**blob["spec"]),0)
        raw=base64.b64decode(blob["weights"],validate=True)
        if len(raw)>650000 or hashlib.sha256(raw).hexdigest()!=blob["sha256"]:
            raise ValueError("checkpoint integrity")
        with np.load(io.BytesIO(raw),allow_pickle=False) as data:
            expected={"step"}|{f"{key}{i}" for key in ("p","m","v") for i in range(len(model.params))}
            if set(data.files)!=expected: raise ValueError("checkpoint keys")
            for key,arr in (("p",model.params),("m",model.m),("v",model.v)):
                for i,a in enumerate(arr):
                    x=data[f"{key}{i}"]
                    if x.shape!=a.shape or x.dtype!=np.float32 or not np.all(np.isfinite(x)):
                        raise ValueError("checkpoint tensor")
                    a[:]=x
            model.step=int(data["step"])
        if model.step!=blob["step"] or model.step<0 or blob["parameters"]!=sum(p.size for p in model.params):
            raise ValueError("checkpoint metadata")
        return model


def train(model,seed,steps,n=TRAIN_PAIRS,batch=BATCH,deadline=float("inf"),focus=None):
    r=np.random.default_rng(stable_seed(seed,"minibatch"))
    d,p,q=datasets(seed,"train",n)
    xp,xq=encode(d,p,model.spec),encode(d,q,model.spec)
    y=np.r_[np.ones(batch,np.float32),np.zeros(batch,np.float32)]
    done=0
    focused=np.flatnonzero(d==DOMAINS.index(focus)) if focus in DOMAINS else None
    for _ in range(steps):
        if time.monotonic()>=deadline: break
        ix=r.integers(0,n,batch)
        if focused is not None:
            ix[:batch//3]=focused[r.integers(0,len(focused),batch//3)]
        model.update(np.concatenate((xp[ix],xq[ix])),y,batch)
        done+=1
    if any(not np.all(np.isfinite(x)) for x in model.params): raise FloatingPointError("training")
    return done


def evaluate(model,rows):
    d,p,q=rows
    pos=model.forward(encode(d,p,model.spec))[0]>0
    neg=model.forward(encode(d,q,model.spec))[0]>0
    both=pos&~neg
    return {"accuracy":float(np.mean(np.r_[pos,~neg])),
            "pair":float(both.mean()),"same":float((pos==neg).mean()),
            "domains":{name:float(both[d==i].mean()) for i,name in enumerate(DOMAINS)}},both


def mutate(spec,op,serial):
    r=np.random.default_rng(stable_seed(serial,op))
    def other(options,old): return r.choice([x for x in options if x!=old])
    if op=="rank": return replace(spec,rank=float(other((0.,.35,.8,1.5),spec.rank)))
    if op=="rate": return replace(spec,lr=float(other((.0003,.001,.002),spec.lr)))
    if op=="widen": return replace(spec,width=int(other(WIDTHS,spec.width)))
    if op=="deepen": return replace(spec,depth=3-spec.depth)
    if op=="activation": return replace(spec,activation=str(other(("tanh","relu","silu"),spec.activation)))
    if op=="features": return replace(spec,features=str(other(("both","raw","digits"),spec.features)))
    return spec


def select(stats,serial):
    for op in MUTATIONS:
        if stats.get(op,{}).get("n",0)<2: return op
    def value(op):
        a=stats[op]
        return (a["dev_sum"] if op=="continue" else a.get("mechanism_dev_sum",0.))/a["n"]+.12*math.sqrt(math.log(serial+1)/a["n"])
    return max(MUTATIONS,key=value)


def paired_p(base,candidate):
    win=int(np.sum(~base&candidate)); loss=int(np.sum(base&~candidate))
    n=win+loss
    if n==0 or win<=loss: return 1.
    return sum(math.comb(n,i) for i in range(win,n+1))/2**n


def experiment(champion,op,serial,deadline,steps=TRIAL_STEPS,n=TRAIN_PAIRS,ev=EVAL_PAIRS,batch=BATCH):
    start=time.monotonic()
    seed=stable_seed("evolution-v3",serial)
    spec=mutate(champion.spec,op,serial)
    candidate,inherited=champion.clone(spec,seed)
    weak=None
    if op=="curriculum":
        previous,_=evaluate(champion,datasets(seed,"dev",ev))
        weak=min(previous["domains"],key=previous["domains"].get)
    done=train(candidate,seed,steps,n,batch,deadline,focus=weak)
    if done<steps:
        return None,None
    # A mutation must beat same-budget continuation, not merely benefit from more training.
    control=None
    control_steps=0
    if op!="continue":
        control,_=champion.clone(champion.spec,seed)
        control_steps=train(control,seed,steps,n,batch,deadline)
        if control_steps<steps:return None,None
    row={"sequence":serial,"seed":seed,"mutation":op,"spec":asdict(spec),
         "inherited":inherited,"steps":done+control_steps,"examples_seen":2*(done+control_steps)*batch,
         "candidate_steps":done,"control_steps":control_steps,"curriculum_focus":weak,
         "parameters":sum(x.size for x in candidate.params)}
    panels={s:datasets(seed,s,ev) for s in ("dev","test","retention")}
    base,cb,ctrl={},{},{}
    raw_candidate={}
    # Select exclusively on development performance; held-out test is only for admission.
    if control is not None:
        cd,_=evaluate(control,panels["dev"])
        md,_=evaluate(candidate,panels["dev"])
        selected="mutation" if md["pair"]>=cd["pair"]+.01 else "control"
    else:selected="continuation"
    winner=control if selected=="control" else candidate
    p=1.;mechanism_p=1.
    for s,rows in panels.items():
        base[s],a=evaluate(champion,rows)
        cb[s],b=evaluate(winner,rows)
        if control is not None:
            ctrl[s],c=evaluate(control,rows)
            raw_candidate[s],m=evaluate(candidate,rows)
            if s=="test":mechanism_p=paired_p(c,m)
        if s=="test":p=paired_p(a,b)
    dev=cb["dev"]["pair"]-base["dev"]["pair"]
    test=cb["test"]["pair"]-base["test"]["pair"]
    alpha=.05/(serial*(serial+1))
    retention=all(cb["retention"]["domains"][d]>=base["retention"]["domains"][d]-.025 for d in DOMAINS)
    safe=all(cb[s]["accuracy"]>=base[s]["accuracy"]-.01 for s in panels)
    accepted=(dev>=.025 and test>=.025 and p<=alpha and retention and safe)
    mechanism_dev=raw_candidate["dev"]["pair"]-ctrl["dev"]["pair"] if control is not None else 0.
    mechanism_test=raw_candidate["test"]["pair"]-ctrl["test"]["pair"] if control is not None else 0.
    mechanism_win=(selected=="mutation" and accepted and mechanism_dev>=.025 and mechanism_test>=.025
                   and mechanism_p<=alpha)
    if selected=="mutation" and not mechanism_win:accepted=False
    weakness=min(cb["dev"]["domains"],key=cb["dev"]["domains"].get)
    row.update(status="COMPLETE",base=base,candidate=cb,control=ctrl,selected=selected,
               mechanism_dev=mechanism_dev,mechanism_test=mechanism_test,mechanism_p=mechanism_p,
               mechanism_win=mechanism_win,weakest_domain=weakness,
               dev_gain=dev,test_gain=test,test_p=p,alpha=alpha,retention_pass=retention,
               accepted=accepted,seconds=round(time.monotonic()-start,3))
    return row,winner if accepted else None
