"""One-factor and joint interventions on routed contributions without re-routing."""
from contextlib import contextmanager, ExitStack
from itertools import combinations
from collections import Counter
import numpy as np
from gates import INV, require, DOMAINS, digest

P=[x["id"] for x in INV["sources"]]
B=[x["id"] for x in INV["blocks"]]
PAIRS=list(combinations(P,2))+list(combinations(B,2))
GROUPS={"no_peers":P,"base_only":B}
GROUPS.update({"without_"+w:[x["id"] for x in INV["blocks"] if x["wave"]==w]
               for w in ("initial","V8","V9")})
GROUPS["without_later"]=[x["id"] for x in INV["blocks"] if x["wave"]!="initial"]
GROUPS.update({"bank_"+p:[x["id"] for x in INV["blocks"] if x["peer"]==p] for p in P})
GROUPS.update({"kind_"+k:[x["id"] for x in INV["blocks"] if x["kind"]==k]
               for k in sorted({x["kind"] for x in INV["blocks"]})})

def resolve(model):
    peers=list(model.iter_peers()); spec=model.config["peer_expansion"]
    require(len(peers)==27 and len(model.peer_ids)==27 and set(model.peer_ids)==set(spec)==
            {x["repo"] for x in INV["sources"]} and model.config["source_backbone"] is None
            and model.config["external_model_routing"] is False and model.max_seq_len==512,"parent identity")
    banks={b.repo:b for _,b in peers}
    modules={}; ids={}
    for peer in INV["sources"]:
        name,p=peer["repo"],peer["id"]
        bank=banks[name]; modules[p]=bank
        rows=spec[name]
        require(bank.revision==peer["revision"] and len(rows)==peer["blocks"]==len(bank.blocks)==len(bank.gains)
                and len({s["block_id"] for s in rows})==len(rows),"bank mismatch")
        remaining=set(range(len(rows)))
        for x in (x for x in INV["blocks"] if x["peer"]==p):
            matches=[j for j in remaining if not x["block_id"] or rows[j]["block_id"]==x["block_id"]]
            require(len(matches)==1,"block cannot be resolved")
            j=matches[0]; remaining.remove(j); s=rows[j]
            require(s["repo"]==name and s["revision"]==peer["revision"] and s["kind"]==x["kind"]
                    and bool(s["block_id"]) and bool(s["source_hashes"]),"block mismatch")
            modules[x["id"]]=bank.blocks[j]
            ids[x["id"]]=digest([name,bank.revision,s["block_id"],s["source_hashes"]])
    require(len(set(ids.values()))==56 and len(set(map(id,modules.values())))==83,"aliased modules")
    return modules,ids

@contextmanager
def intervene(modules, keys, factor=0.):
    require(len(set(keys))==len(keys) and factor in (0.,1.25),"intervention")
    selected=set(keys)
    require(not any(x["peer"] in selected and x["id"] in selected for x in INV["blocks"]),"nested masks")
    with ExitStack() as stack:
        for key in keys:
            handle=modules[key].register_forward_hook(lambda module,args,output: output*factor)
            stack.callback(handle.remove)
        yield

def summarize(base,off,eps):
    diff=base[0]-off[0]; win=base[1]&~off[1]; lost=off[1]&~base[1]
    shift=diff.mean(axis=(1,2))
    label="unresolved"
    if min(shift)>eps and not lost.any() and all(win.any(axis=(1,2))):
        label="useful"
    if max(shift)<-eps and not win.any() and all(lost.any(axis=(1,2))):
        label="harmful"
    return dict(label=label,logp=shift.tolist(),wins=int(win.sum()),losses=int(lost.sum()),
                by_domain=diff.mean(axis=(0,2)).tolist())

def interaction(base,a,b,ab,eps):
    # U(full) - U(-i) - U(-j) + U(-ij). Higher U means better conditional log score.
    di,dj,dij=[(base[0]-row[0]).mean(axis=(1,2)) for row in (a,b,ab)]
    cross=di+dj-dij
    label="unresolved"
    if max(abs(di))<=eps and max(abs(dj))<=eps and min(dij)>2*eps:
        label="redundancy_candidate"
    elif max(cross)<-2*eps and (max(di)<-eps or max(dj)<-eps):
        label="destructive_candidate"
    elif min(cross)>2*eps and min(di)>eps and min(dj)>eps:
        label="synergy_candidate"
    return label,cross.tolist(),dij.tolist()

def scan(score,eps=0.002):
    """score returns two disjoint 4-domain development panels of shape (2,4,4)."""
    def read(keys):
        x,y=score(keys)
        require(x.shape==y.shape==(2,4,4) and np.isfinite(x).all() and (x<=0).all()
                and y.dtype==bool,"invalid conditional scores")
        return x.astype(np.float64),y
    full=read(())
    singles={k:read((k,)) for k in P+B}
    groups={k:summarize(full,read(tuple(v)),eps) for k,v in GROUPS.items()}
    pairs={}; counts=Counter()
    for i,j in PAIRS:
        lab,cross,joint=interaction(full,singles[i],singles[j],read((i,j)),eps)
        counts[lab]+=1
        pairs[i+"+"+j]=[lab,cross,joint]
    restored=read(())
    require(all(np.array_equal(a,b) for a,b in zip(full,restored)) and len(pairs)==1891,"restoration or coverage")
    return dict(domains=DOMAINS,full_logp=float(full[0].mean()),full_conditional_hits=int(full[1].sum()),
                singles={k:summarize(full,v,eps) for k,v in singles.items()},groups=groups,
                interactions=pairs,pair_counts=dict(counts),pairs=len(pairs),eps=eps,restored=True,
                complete=True,forward_panels=2*(2+83+len(groups)+len(pairs)),promotion=False)
