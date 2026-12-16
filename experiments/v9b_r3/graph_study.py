"""CPU only. Frozen Vincent classes on random test matrices. No private weight or scorer inputs."""
import json
import numpy as np
from binary_tasks import data, DOMAINS, require, digest, HERE
from ledger import SEEDS
from native_screen import fingerprint
from test_native import fixture

MODES=("pooled","gold","last","shuffled","kd_only","no_gate")

def teacher(train):
    # Four-fold by complete pairs. A training-only kernel on character trigrams,
    # including quadratic interactions. No exposed boolean program or test vocabulary.
    grams=[set(s.lower()[j:j+3] for j in range(len(s)-2)) for s,*_ in train]
    vocab=sorted(set().union(*grams))
    X=np.array([[float(k in row) for k in vocab] for row in grams])
    X/=np.linalg.norm(X,axis=1,keepdims=True)
    K=(X@X.T)**2
    y=np.array([2*r[1]-1 for r in train])
    folds=np.array([r[4]//2 for r in train])
    logits=np.zeros(len(train))
    for i in range(4):
        learn=folds!=i
        w=np.linalg.solve(K[learn][:,learn]+.02*np.eye(learn.sum()),y[learn])
        logits[~learn]=K[~learn][:,learn]@w
    return 1/(1+np.exp(-4*logits))

def cache(torch,model,tok,items):
    feats=[]
    with torch.no_grad():
        for j in range(0,len(items),16):
            queries=items[j:j+16]
            seq=[tok.encode(tok.render_chat([dict(role="user",content=r[0])],add_generation_prompt=True))
                 for r in queries]
            w=max(map(len,seq))
            require(w<=model.max_seq_len,"context overflow")
            ids=torch.tensor([s+[tok.pad_token_id]*(w-len(s)) for s in seq])
            out=model(ids)
            zero,one=tok.encode("0")[0],tok.encode("1")[0]
            for i,s in enumerate(seq):
                h=out["hidden"][i,:len(s)]
                z=out["logits"][i,len(s)-1]
                feats.append(torch.cat([h[2:-2].mean(0),h[-1],(z[one]-z[zero]).reshape(1)]))
    return torch.stack(feats)

def fit(torch,features,truth,teach,seed,mode,axis):
    import torch.nn.functional as F
    rng=np.random.default_rng(seed)
    n=256
    ids=np.arange(n)
    rows=np.concatenate([rng.permutation(n) for _ in range(12)]).reshape(-1,32)
    train=features[:n]
    replay=(train[:,-1]>0)==(truth[:n]>0)
    replay_rows=rng.choice(ids[replay.numpy()],(len(rows),16))
    x=features[:,16:32] if mode=="last" else features[:,:16]
    x=(x-x[:n].mean(0))/x[:n].std(0).clamp_min(1.e-5)
    if mode=="shuffled":
        x=x.clone()
        x[:n]=x[rng.permutation(n)]
    base=features[:,-1]
    # Hidden residual projected onto the frozen 1 minus 0 head direction.
    w=torch.nn.Parameter(torch.tensor(rng.normal(0,.2,(16,8)),dtype=x.dtype))
    u=torch.nn.Parameter(torch.zeros(8,16))
    gate=torch.nn.Parameter(torch.zeros(16))
    params=[w,u,gate]
    optim=torch.optim.Adam(params,lr=.01)
    def forward(ix,enabled=True):
        if not enabled: return base[ix]
        correction=(torch.tanh(x[ix]@w)@u)@axis
        g=torch.sigmoid(x[ix]@gate)
        return base[ix]+correction*(g if mode!="no_gate" else 1.)
    require(torch.equal(forward(ids),base[:n]),"zero initialization")
    for j,(sample,mem) in enumerate(zip(rows,replay_rows)):
        optim.zero_grad()
        target=truth[sample] if mode=="gold" else teach[sample]
        loss=F.binary_cross_entropy_with_logits(forward(sample),target)
        kl=F.binary_cross_entropy_with_logits(forward(mem),torch.sigmoid(base[mem]))
        loss=loss+(0 if mode=="kd_only" else 2)*kl
        require(torch.isfinite(loss).item(),"nonfinite")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        optim.step()
    with torch.no_grad():
        ix=np.arange(len(features))
        require(torch.equal(forward(ix,False),base),"disabled parity")
        return (forward(ix)>0).numpy()

def run(torch):
    torch.set_num_threads(1)
    banks=data()
    items=[r for rows in banks.values() for r in rows]
    truth=torch.tensor([float(r[1]) for r in items])
    teach=torch.tensor(teacher(banks["train"]),dtype=truth.dtype)
    results=[]
    vectors={d:{} for d in ("dev1","dev2")}
    for seed in SEEDS:
        model,tok=fixture(torch,seed)
        before=fingerprint(torch,model,lambda:None)
        allx=cache(torch,model,tok,items)
        axis=(model.lm_head.weight[tok.encode("1")[0]]-model.lm_head.weight[tok.encode("0")[0]])
        correct={"frozen":(allx[:,-1]>0).numpy()==truth.numpy()}
        for mode in MODES: correct[mode]=fit(torch,allx,truth,teach,seed,mode,axis)==truth.numpy()
        require(before==fingerprint(torch,model,lambda:None),"parent mutated")
        rec={"seed":seed}
        for i,name in enumerate(banks):
            if name=="train": continue
            ix=slice(256*i,256*i+256)
            ref=correct["frozen"][ix]
            rec[name]={}
            for k,v in correct.items():
                c=v[ix]
                both=c.reshape(4,4,8,2).all(-1)
                rec[name][k]={"pairs":int(both.sum()),"domain":both.sum((1,2)).tolist(),
                              "items":int(c.sum()),"lost":int((ref&~c).sum())}
                if name in vectors: vectors[name].setdefault(k,[]).append(both.astype(float))
        results.append(rec)
    comparisons={}
    rng=np.random.default_rng(271828)
    draws=rng.integers(0,4,(10000,4,4))
    for name,bank in vectors.items():
        for k in bank:
            if k=="pooled": continue
            changes=(np.array(bank["pooled"])-bank[k]).mean(axis=(0,3))
            boot=changes[np.arange(4)[None,:,None],draws].mean(axis=(1,2))
            low=float(np.quantile(boot,.05/(2*len(MODES)),method="lower"))
            comparisons[name+"-"+k]=dict(gain=round(float(changes.mean()),6),lower=round(low,6),
                  passes=bool(low>0 and (k!="frozen" or (changes.mean()>=.05 and min(changes.mean(1))>=0))))
    return dict(domain_order=DOMAINS,development_only=True,teacher_oof=int(((teach>.5)==truth[:256]).sum()),
                prompts=digest([r[0] for r in items]),task="binary_xor",train_steps=96,
                inputs_per_update=[32,16],rank=8,params=272,results=results,comparisons=comparisons,
                retention=all(x["retain"]["pooled"]["lost"]==0 for x in results),
                matched=all(s["passes"] for s in comparisons.values()),promotion=False)

