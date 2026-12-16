"""Paired developmental comparisons. Never an authorization to promote."""
from collections import defaultdict
import numpy as np
from experiments.v9b_next.common import check,digest
from .tasks import SEEDS

def bits(report):
    mask=report['mask']
    check(set(mask)<={'0','1'} and len(mask)==report['n']>0 and len(mask)%2==0,'mask')
    v=np.array([int(x) for x in mask])
    check(int(v.sum())==report['correct'] and int(paired(v).sum())==report['pairs'],'score drift')
    return v

def paired(v):
    return v[...,::2]*v[...,1::2]

def delta(old,new):
    a,b=bits(old),bits(new)
    check(a.shape==b.shape,'unpaired')
    return dict(lost=int((a>b).sum()),gained=int((b>a).sum()),before=int(a.sum()),after=int(b.sum()))

def verify(rows,report):
    v=bits(report)
    check(len(v)==len(rows),'coverage')
    by=defaultdict(int)
    for r,i in zip(rows,v):
        by[r.domain]+=int(i)
    check({k:w for k,w in by.items() if w}==report['domains'],'domain mismatch')
    return v

def summarize(rows,trials,arm,controls,target,retention,seeds=SEEDS):
    """Stratify by domain, resample programs (binding uses ordered key pairs).
    Seeds are repeated measures of the same tasks, never independent item counts.
    """
    check(set(trials)==set(seeds) and len(set(seeds))>=3 and controls and arm not in controls and retention,'incomplete')
    records={}
    for seed in seeds:
        trial=trials[seed]
        candidate=trial[arm]
        old={k:delta(trial['before'][k],candidate[k]) for k in retention}
        c=verify(rows,candidate[target])
        comparisons={}
        for ctrl in controls:
            b=verify(rows,trial[ctrl][target])
            diff=paired(c)-paired(b)
            domains={d:int(sum(i-j for r,i,j in zip(rows,c,b) if r.domain==d))
                     for d in sorted({r.domain for r in rows})}
            comparisons[ctrl]=dict(item_delta=delta(trial[ctrl][target],candidate[target]),
                  pair_gain=float(diff.mean()),domains=domains,
                  passed=bool(diff.mean()>=.05 and min(domains.values())>=0))
        records[seed]=dict(retention=old,controls=comparisons,passed=(
            not any(v['lost'] for v in old.values()) and all(v['passed'] for v in comparisons.values())))
    rng=np.random.default_rng(912)
    intervals={}
    for ctrl in controls:
        gains=np.mean([paired(bits(v[arm][target]))-paired(bits(v[ctrl][target]))
                       for v in trials.values()],axis=0)
        groups=defaultdict(lambda:defaultdict(list))
        for r,x in zip(rows[::2],gains):
            groups[r.domain][r.ops or r.keys].append(x)
        dist=np.zeros(10000)
        for d,values in groups.items():
            sizes=np.array([len(v) for v in values.values()])
            totals=np.array([sum(v) for v in values.values()])
            idx=rng.integers(len(sizes),size=(10000,len(sizes)))
            dist+=totals[idx].sum(1)/sizes[idx].sum(1)*sizes.sum()/len(gains)
        intervals[ctrl]=dict(mean=float(gains.mean()),clusters=sum(map(len,groups.values())),
            exploratory95=np.quantile(dist,[.025,.975]).tolist())
    return dict(arm=arm,target=target,rows=digest([r.prompt for r in rows]),seeds=records,
                contrasts=intervals,screen_pass=all(r['passed'] for r in records.values())
                and all(c['exploratory95'][0]>0 for c in intervals.values()),promotion=False)
