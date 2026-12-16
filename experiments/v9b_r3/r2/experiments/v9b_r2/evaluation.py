"""Private evaluator utilities. Keep score vectors and challenge content out of research logs."""
import re, unicodedata
from collections import defaultdict
from itertools import combinations
import numpy as np
from gates import require, DOMAINS, sha64, digest

def normalize(s):
    s=unicodedata.normalize("NFKC",s).casefold()
    s="".join(c for c in s if unicodedata.category(c)!="Cf")
    return " ".join(re.findall(r"[^\W\d_]+|\d+(?:\.\d+)?|[+\-*/=<>%]",s))

def keys(s):
    normalized=normalize(s)
    require(normalized,"empty question")
    t=tuple(re.sub(r"\d+(?:\.\d+)?","#",normalized).split())
    return normalized,t,{t[i:i+8] for i in range(len(t)-7)},{t[i:i+3] for i in range(len(t)-2)}

def block_overlap(queries,prior):
    """Small candidate side, streaming history. Prefilter trigrams before Jaccard."""
    targets=set(); windows=set(); fingerprints=[]; index=defaultdict(list)
    for q in queries:
        _,t,w,g=keys(q)
        targets.add(t); windows.update(w)
        if g:
            for k in g: index[k].append(len(fingerprints))
            fingerprints.append(g)
    for p in prior:
        _,t,w,g=keys(p)
        require(t not in targets and not windows.intersection(w),"masked prompt or 8-token collision")
        for j in {i for gram in g for i in index.get(gram,())}:
            other=fingerprints[j]
            require(len(g&other)<.75*len(g|other),"near-duplicate question")

def firewall(splits):
    require(all(splits.values()),"empty split")
    ids=set(); used=set(); prompts=set()
    for name,rows in splits.items():
        families=set()
        for row in rows:
            q=normalize(row["prompt"])
            require(q not in prompts and row["id"] not in ids and row["split"]==name and
                    row["family"] and row["derivation"],"duplicate ID, text or split drift")
            ids.add(row["id"]); prompts.add(q)
            families.update((("family",row["family"]),("derivation",row["derivation"])))
        require(not used.intersection(families),"family or derivation reuse")
        used.update(families)
    for a,b in combinations(splits,2):
        block_overlap((x["prompt"] for x in splits[a]),(x["prompt"] for x in splits[b]))

def fixed(before,after,scanner,panel):
    require(panel=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical digest")
    x,y,s=map(np.asarray,(before,after,scanner))
    require(all(a.shape==(176,) and a.dtype==bool for a in (x,y,s)) and x.sum()==12
            and s.sum()==20 and (x&s).sum()==8,"historical parity")
    return dict(wins=int((y&~x).sum()),losses=int((x&~y).sum()),correct=int(y.sum()),
                scanner=int((s&y).sum()),passes=bool(y.sum()>12 and (y&s).sum()>11
                and (y&~s).sum()>4 and not (x&~y).any()))

CONTROLS=("parent","shuffled","gold_only","all_traces","scratch","kd_only","majority")
def blind_scores(candidate,controls,ids,domains,families,attestation,*,peer_kd,additional=()):
    """One locked candidate, 32 equal clusters x 8 cases per domain, no missing rows."""
    comparisons=CONTROLS+(("trace_match",) if peer_kd else ())+tuple(additional)
    require(len(set(comparisons))==len(comparisons),"duplicate controls")
    require(set(controls)==set(comparisons),"controls")
    require(attestation["predictions_manifest"]==digest([candidate,controls]),"prediction manifest")
    require(len(ids)==len(set(ids))==len(domains)==len(families)==1024 and set(domains)==set(DOMAINS),
            "panel coverage")
    require(attestation["ordered_keys"]==digest(list(zip(ids,domains,families))) and
            all(sha64(attestation[k]) for k in ("frozen_candidate","scorer","panel","exclusion_report",
                                               "custody","predictions_manifest")) and
            all(attestation[k] is True for k in ("held_until_freeze","independent_review","unspent",
                                                  "overlap_cleared","retention_pass","no_unsafe_increase")),
            "evaluator attestations")
    def vector(pred):
        require(set(pred)==set(ids) and all(type(v) is bool for v in pred.values()),"missing ID or invalid grade")
        return np.asarray([pred[k] for k in ids],dtype=float)
    grouped=defaultdict(list)
    for i,(d,f) in enumerate(zip(domains,families)):
        grouped[d,f].append(i)
    require(len(set(families))==len(grouped)==128 and all(len(v)==8 for v in grouped.values()),"cluster reuse")
    indices=[[v for (dom,_),v in grouped.items() if dom==d] for d in DOMAINS]
    require(all(len(v)==32 for v in indices),"domain weights")
    rng=np.random.default_rng(271828)
    draws=rng.integers(0,32,(10000,4,32))
    candidate=vector(candidate)
    scores={}
    for name in comparisons:
        base=vector(controls[name]); delta=candidate-base
        mean_cluster=delta[np.asarray(indices)].mean(axis=2)
        dist=mean_cluster[np.arange(4)[None,:,None],draws].mean(axis=(1,2))
        lower=float(np.quantile(dist,.05/len(comparisons),method="lower"))
        by=mean_cluster.mean(axis=1)
        scores[name]=dict(gain=float(delta.mean()),lower=lower,wins=int((delta>0).sum()),
                          losses=int((delta<0).sum()),by_domain=dict(zip(DOMAINS,by.tolist())),
                          passes=bool(lower>0 and delta.mean()>=(.05 if name=="parent" else 0)
                                      and (name!="parent" or min(by)>=0)))
    return dict(n=1024,correct=int(candidate.sum()),comparisons=scores,
                evidence_gate=all(s["passes"] for s in scores.values()),promotion=False)

def pilot_decision(results,parent,n,peer_kd):
    """Per-seed feasibility only. Does not confer permission to scale, train or publish."""
    from adapter import SEEDS, ARMS, POSITIVE_ARMS, BATCH, STEPS
    arms=POSITIVE_ARMS if peer_kd else ARMS
    require(set(results)=={f"{s}/{a}" for s in SEEDS for a in arms},"partial pilot")
    require(len({r["trainable"] for r in results.values()})==1 and all(
        r["updates"]==STEPS and sum(r["token_slots"])==BATCH*STEPS and
        r["correct"]==parent+r["wins"]-r["losses"] and 0<=r["correct"]<=n
        for r in results.values()),"unmatched pilot")
    failures=[]
    for seed in SEEDS:
        x=results[f"{seed}/selective"]
        alt=max(results[f"{seed}/{a}"]["correct"] for a in arms if a!="selective")
        if x["replay_losses"] or x["losses"]:
            failures.append(f"{seed}/regression")
        if (x["correct"]-parent)/n<.05 or x["correct"]<=alt:
            failures.append(f"{seed}/no_unique_gain")
    return dict(eligible_for_independent_review=not failures,failures=failures,promotion=False)
