"""Train lightweight readouts on text. Synthetic proxy only, with an explicit external sum."""
import re
import numpy as np

SEEDS=(127,131,137)
UPDATES=120
ARMS=("supervised","scratch","kd_only","kd_replay","shuffle","gated","factor","factor_shuffle","factor_gold")
HEADS=np.array([-1,0,1])
def words(s): return re.findall(r"[a-z]+",s.lower())

def prepare(rows):
    # Derive segments from which unigrams appear in plain replay and modified lessons.
    # Schema knowledge is shared. No event lexicon or semantic labels at inference.
    vocab=sorted({w for text,*_ in rows for w in words(text)})
    old={w for text,_,_,plain in rows if plain for w in words(text)}
    first={words(t)[0] for t,_,_,plain in rows if not plain}
    last={words(t)[-1] for t,_,_,plain in rows if not plain}
    return [("<bias>","bias")]+[(w,"action" if w in old else
            "modifier" if w in first & last else "syntax") for w in vocab]

def features(strings,vocab):
    return np.array([[1]+[float(w in words(t)) for w,_ in vocab[1:]] for t in strings],dtype=float)

def softmax(z):
    exp=np.exp(z-z.max(axis=-1,keepdims=True))
    return exp/exp.sum(axis=-1,keepdims=True)

def logits(x,w):
    return (x@w).reshape(-1,2,3)

def predict(x,w,parent,vocab,arm="parent",drop=(),off=False):
    # Parent reads unmodified action. Direct arms average two estimates. Factor arms
    # multiply signed action by signed application. Gate defaults to identity on plain rows.
    p=logits(x,parent)
    if off or arm=="parent": return p.mean(1).argmax(-1)-1
    mask=np.array([kind not in drop for _,kind in vocab])
    residual=logits(x*mask,w)
    use=x[:,[k=="modifier" for _,k in vocab]].sum(1)>0
    if arm.startswith("factor"):
        a,b=(residual.argmax(-1)-1).T
        return np.where(use,a*b,p.mean(1).argmax(-1)-1)
    if arm=="scratch": return residual.mean(1).argmax(-1)-1
    return (p+residual*(use if arm=="gated" else np.ones(len(x)))[:,None,None]).mean(1).argmax(-1)-1

def fit(rows,seed):
    vocab=prepare(rows)
    text,a,b,old=zip(*rows)
    x=features(text,vocab)
    old=np.array(old)
    y=np.array(a)*np.array(b)
    truth=np.stack([y,y],axis=1)
    roles=np.array([a,b]).T
    # An analytic logit teacher, derived from the counterfactual slope of the final
    # or intermediate and settled balances. No source-model logits are available.
    def targets(z,soft):
        if not soft: return np.eye(3)[z+1]
        return softmax(-2.*(z[:,:,None]-HEADS)**2)
    rng=np.random.default_rng(seed)
    order=[rng.choice(len(x),64,replace=False) for _ in range(UPDATES)]
    parent=np.zeros((x.shape[1],6))
    for _ in range(UPDATES):
        err=softmax(logits(x[old],parent))-targets(truth[old],False)
        parent-=.7*x[old].T@err.reshape(-1,6)/old.sum()
    p=logits(x,parent)
    params={}
    perm=np.arange(len(x))
    perm[~old]=rng.permutation(perm[~old])
    for arm in ARMS:
        w=np.zeros_like(parent)
        factor=arm.startswith("factor")
        target=targets(roles if factor else truth,arm not in ("supervised","scratch","factor_gold"))
        if "shuffle" in arm: target=target[perm]
        prior=np.zeros_like(p) if factor or arm=="scratch" else p
        # kd_only touches the same minibatches but masks out all replay supervision.
        # On gated arms the plain-input identity branch is enforced again at inference.
        for idx in order:
            z=prior[idx]+logits(x[idx],w)
            err=softmax(z)-target[idx]
            if arm=="kd_only": err[old[idx]]=0.
            if arm in ("gated","factor","factor_shuffle","factor_gold"):
                # Extra logit-retention KL on the ungated readout, before hard fallback.
                ref=p[idx].copy()
                if factor: ref[:,1]=np.array([-4.,-4.,4.])
                err+=old[idx,None,None]*(softmax(z)-softmax(ref))
            w-=.7*x[idx].T@err.reshape(-1,6)/len(idx)
        assert np.isfinite(w).all()
        params[arm]=w
    return parent,params,vocab

def parse(q):
    lines=q.splitlines()
    if len(lines)<3: raise ValueError("missing lines")
    amounts=[re.findall(r"\d+",s) for s in lines[:-1]]
    if not all(len(a)==1 for a in amounts): raise ValueError("ambiguous amount")
    return int(amounts[0][0]),lines[1:-1],[int(a[0]) for a in amounts[1:]]

def bank(prompts,vocab):
    start=[]; text=[]; nums=[]; idx=[]
    for i,q in enumerate(prompts):
        opening,lines,amounts=parse(q)
        start.append(opening);text.extend(lines);nums.extend(amounts);idx.extend([i]*len(lines))
    x=features(text,vocab)
    def compute(w,parent,arm,drop=(),off=False):
        c=predict(x,w,parent,vocab,arm,drop,off)
        return np.array(start)+np.bincount(idx,c*np.array(nums),minlength=len(start)).astype(int)
    return compute
