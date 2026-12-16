"""Positive and negative controls on a planted classification problem, never a V9B score."""
import json, time
import numpy as np
from adapter import POSITIVE_ARMS,SEEDS,fit,residual
from attribution import scan, P, B
from gates import require,digest
from curriculum import build

def planted(mask):
    # U(1,2) includes a harmful interaction. 3,4 implement perfect substitutes.
    # 5 and 6 make a useful conjunction. 7 has a negative main effect.
    z=set(mask); signal=0.
    for keys in (P,B):
        a,b,c,d,e,f,g=[float(x not in z) for x in keys[:7]]
        signal+=.25*a+.25*b-.45*a*b+.3*max(c,d)+.5*e*f-.1*g
    v=np.full((2,4,4),-4.+signal)
    return v, v>=np.array([-2.55,-2.45,-2.55,-2.45])

def simulation():
    rng=np.random.default_rng(20261216)
    # A weak four-way linear readout sees noisy features. A stronger simulator
    # can see the underlying linear rule. The model never receives the labels as inputs.
    W=np.eye(24,4)
    truth=rng.normal(size=(20,4))/np.sqrt(20)
    def sample(n):
        u=rng.normal(size=(n,20))
        signal=u@truth
        x=np.column_stack([signal*.52+rng.normal(size=(n,4))*.72,u])
        return x,signal.argmax(1),signal*3
    x,y,T=sample(896)
    pool,label,soft=sample(512)
    inds=np.flatnonzero((pool@W).argmax(1)==label)
    require(len(inds)>=128,"fixture replay")
    h=np.vstack([x,pool[inds[:128]]])
    Y=np.r_[y,label[inds[:128]]]; teacher=np.vstack([T,soft[inds[:128]]])
    role=np.repeat([0,1,2],[512,384,128])
    eligible=(teacher.max(1)-np.partition(teacher,-2,axis=1)[:,-2]>.5)
    dev,correct,_=sample(512)
    old,old_y,_=sample(512)
    retained=(old@W).argmax(1)==old_y
    frozen=(dev@W).argmax(1)==correct
    frozen_hash=digest([h.tolist(),W.tolist()])
    report={}
    for mode in POSITIVE_ARMS:
        results=[]
        for seed in SEEDS:
            params,budget=fit(h,W,Y,role,eligible,teacher,mode,seed)
            preds=(residual(dev,params,scratch=mode=="scratch")@W).argmax(1)==correct
            after=(residual(old,params,scratch=mode=="scratch")@W).argmax(1)==old_y
            require(np.array_equal(residual(dev,params,False)@W,dev@W),"disabled parity")
            results.append(dict(seed=seed,correct=int(preds.sum()),wins=int((preds&~frozen).sum()),
                                losses=int((~preds&frozen).sum()),retention_losses=int((~after&retained).sum()),
                                **budget))
        report[mode]=results
    require(digest([h.tolist(),W.tolist()])==frozen_hash,"mutation")
    return dict(seed=20261216,dev=512,old=512,previously_correct=int(retained.sum()),parent=int(frozen.sum()),
                results=report,disabled_exact=True,base_unchanged=True)

def run():
    start=time.monotonic()
    mapping=scan(planted)
    assert mapping["interactions"]["P01+P02"][0]=="destructive_candidate"
    assert mapping["interactions"]["B03+B04"][0]=="redundancy_candidate"
    assert mapping["interactions"]["B05+B06"][0]=="synergy_candidate"
    return dict(scope="planted four-class CPU diagnostic only",native_v9b=False,
                synthetic_pair_counts=mapping["pair_counts"],paired_conditions=mapping["pairs"],
                synthetic_singles=len(mapping["singles"]),groups=len(mapping["groups"]),
                curriculum_sha256=digest(build()),adapter=simulation(),seconds=time.monotonic()-start,
                promotion=False)

if __name__=="__main__":
    print(json.dumps(run(),sort_keys=True,allow_nan=False,indent=2))
