"""Fixed development-only panels and matched cohort. No sealed input or external data."""
import hashlib
from collections import defaultdict
from fractions import Fraction
from copy import deepcopy

DOMAINS=("funding","margin","pnl","sizing")
def new_tasks():
    # Deterministic fictional operands, two independent integer/rational calculations.
    out=[]
    def row(f,part,q,y,check):
        if Fraction(y)!=Fraction(check) or Fraction(y).denominator!=1:raise ValueError("oracle drift")
        q+=" Give only the final ANSWER: line."
        out.append(dict(id="r7-dev-"+hashlib.sha256(q.encode()).hexdigest(),panel=part,family=f,prompt=q,expected=str(int(y))))
    for i,(a,b,c,d) in enumerate(((7,13,3,2),(11,17,5,4),(19,23,7,6))):
        row("funding","transfer",f"A fictional ledger credits {a} units on each of {b} intervals. Total credited?",a*b,sum([a]*b))
        row("margin","transfer",f"A demo broker uses leverage {c} and exposure {a*b*c} units. How much collateral is required?",a*b,Fraction(a*b*c,c))
        row("pnl","transfer",f"An imaginary inventory contains {c} units bought at {a} and sold at {b} each. Gross gain?",(b-a)*c,b*c-a*c)
        row("sizing","transfer",f"A simulation allows a loss budget of {a*b+d} units and each item risks {b}. Maximum whole items?",a,(a*b+d)//b)
        row("funding","composition",f"A fictional cash ledger receives {a} per cycle for {b+c} cycles, then pays a flat charge of {d}. Net amount?",a*(b+c)-d,sum([a]*(b+c))-d)
        row("margin","composition",f"A paper account reserves collateral at leverage {c} against {a*b*c} units of exposure and additionally reserves {d} units. Total reserve?",a*b+d,Fraction(a*b*c,c)+d)
        row("pnl","composition",f"A model inventory sells {c} units at {b+d}, bought at {a}; aggregate commission is {d}. Net gain?",(b+d-a)*c-d,(b+d)*c-a*c-d)
        row("sizing","composition",f"A toy loss budget is {a*(b+d)+c}; per-unit loss {b} plus charge {d}. Maximum whole units within the budget?",a,(a*(b+d)+c)//(b+d))
    result=sorted(out,key=lambda r:(r["panel"]!="transfer",DOMAINS.index(r["family"]),r["id"]))
    if len({x["id"] for x in result})!=24:raise ValueError("development duplicate")
    return result

def qualification(old,structured,known):
    # Existing training-only arithmetic generators, never their validation
    # splits. Fixed oversampling of scanner (prior measured skill), disclosed.
    groups=defaultdict(dict)
    for r in old+structured:
        p=r["provenance"]
        if p["split"]!="train":raise ValueError("foreign split")
        q=r["messages"][0]["content"]
        if q in known:continue
        item=dict(id=r["id"],panel="prior_training_qualification",family=p["family"],prompt=q,expected=p["exact_answer"])
        groups[p["family"]][q]=item
    rows=[]
    for f in sorted(groups):
        n=24 if f=="scanner" else 6
        g=sorted(groups[f].values(),key=lambda r:hashlib.sha256(("r7-qualification-v1:"+r["id"]).encode()).hexdigest())
        if len(g)<n:raise ValueError("qualification shortage")
        rows+=g[:n]
    if len(rows)>96 or len({r["prompt"] for r in rows})!=len(rows):raise ValueError("qualification bound")
    return rows

def lock_retention(pool,bits):
    if len(pool)!=len(bits):raise ValueError("qualification length")
    groups=defaultdict(list)
    for r,ok in zip(pool,bits):
        if ok:groups[r["family"]].append(r)
    if len(groups)<2 or sum(map(len,groups.values()))<12:return []
    chosen=[]
    while len(chosen)<12:
        for f in sorted(groups):
            if groups[f] and len(chosen)<12:chosen.append(groups[f].pop(0))
    return chosen

COHORT_WIDTHS=(256,384,512)

def cohort(tok,eligible,guard,report):
    """Select the smallest common native context bound using training lengths only.
    Never truncate, relax provenance, or select from development outcomes.
    Keep fixed domains, >=4 pairs per domain, 4 updates and 8 unique rows.
    """
    from experiments.v9b_round5.curriculum import make_row
    pools=defaultdict(list)
    capacity={str(w):{f:0 for f in DOMAINS} for w in COHORT_WIDTHS}
    report["cohort_capacity"]=capacity
    report["cohort_input"]={f:0 for f in DOMAINS}
    report["stage"]="COHORT_ENCODE"
    for row,d in eligible:
        guard()
        family=d["family"]
        if family not in DOMAINS:continue
        report["cohort_input"][family]+=1
        a=deepcopy(row);a["provenance"]["family"]=family
        b=deepcopy(a);b["messages"][1]["content"]=d["compact"]
        x,y=make_row(tok,a,512),make_row(tok,b,512)
        if x is None or y is None:continue
        if x.ids[:x.prompt]!=y.ids[:y.prompt] or x.key!=y.key:
            report["stage"]="COHORT_PREFIX"
            raise ValueError("matched prefix")
        if not all(z.split=="train" and 0<z.prompt<=z.answer<z.end<=len(z.ids)<=512 for z in (x,y)):
            report["stage"]="COHORT_ROW_CONTRACT"
            raise ValueError("matched row contract")
        width=max(len(x.ids),len(y.ids))
        pools[family].append((x,y))
        for w in COHORT_WIDTHS:
            if width<=w:capacity[str(w)][family]+=1
    selected=next((w for w in COHORT_WIDTHS if min(capacity[str(w)].values())>=4),None)
    if selected is None:
        report["stage"]="COHORT_CAPACITY"
        return [],capacity["512"]
    report["cohort_selected_width"]=selected
    counts=capacity[str(selected)]
    schedule=[]
    report["stage"]="COHORT_SELECT"
    for f in DOMAINS:
        rows=sorted((pair for pair in pools[f] if max(map(lambda z:len(z.ids),pair))<=selected),
                    key=lambda r:hashlib.sha256(("r7-actual-disposable:"+r[0].key).encode()).hexdigest())
        schedule.append((rows[0],rows[1][0]))
    keys={a.key for (a,_),r in schedule}|{r.key for _,r in schedule}
    if len(keys)!=8:raise ValueError("cohort overlap")
    return schedule,counts

def paired(a,b):
    if len(a)!=len(b):raise ValueError("paired length")
    return dict(n=len(a),correct=sum(b),wins=sum(y and not x for x,y in zip(a,b)),losses=sum(x and not y for x,y in zip(a,b)))
def compare(parent,candidate):
    if len(parent)!=36 or len(candidate)!=36:raise ValueError("fixed panels")
    return {k:paired(parent[i*12:(i+1)*12],candidate[i*12:(i+1)*12]) for i,k in enumerate(("retention","transfer","composition"))}
def gate(a,b):
    return all(v["retention"]["losses"]==v["composition"]["losses"]==0 and v["transfer"]["wins"]>v["transfer"]["losses"] for v in (a,b))
