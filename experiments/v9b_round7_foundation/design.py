"""New diagnostic-only classifications and fixed sampling; unchanged official scorer."""
from collections import defaultdict
from decimal import Decimal
import math

def probes(pool):
    groups=defaultdict(list)
    for t in pool:groups[t["family"]].append(t)
    if len(groups)!=12:raise ValueError("qualification families")
    out=[]
    for f in sorted(groups):
        rows=groups[f]
        a=rows[0]
        b=next((r for r in rows[1:] if Decimal(r["expected"])!=Decimal(a["expected"])),None)
        if b is None:raise ValueError("no distinct same-family foil")
        out.append((a,b))
    return out

def partition(tok,ids,p):
    """Classify assistant target positions by actual decoded boundaries.
    A piece spanning the header/value boundary is counted separately.
    """
    if not 0<p<len(ids)-2 or list(ids[-2:])!=[tok.special_to_id["<|vincent_end|>"],tok.eos_token_id]:
        raise ValueError("assistant boundary")
    text=tok.decode(ids[p:-2])
    if not text.startswith("ANSWER: ") or not text[8:]:raise ValueError("answer contract")
    names=[];prev=0
    for i in range(p,len(ids)-2):
        prefix=tok.decode(ids[p:i+1])
        # UTF-8 partial pieces are not expected in ASCII numeric references.
        if not text.startswith(prefix) or len(prefix)<=prev:raise ValueError("piece boundary")
        end=len(prefix)
        names.append("header" if end<=8 else "value" if prev>=8 else "mixed")
        prev=end
    names+=["end_turn","eos"]
    if len(names)!=len(ids)-p or "value" not in names and "mixed" not in names:
        raise ValueError("missing numeric content")
    return names

def paired(before,after):
    if len(before)!=len(after) or not before or any(type(x) is not bool for x in [*before,*after]):
        raise ValueError("paired panel")
    return dict(n=len(before),correct=sum(after),wins=sum(not x and y for x,y in zip(before,after,strict=True)),
                losses=sum(x and not y for x,y in zip(before,after,strict=True)))

def summarize_teacher(rows):
    if not rows:raise ValueError("empty teacher report")
    fields=("header","value","mixed","end_turn","eos")
    out={}
    for f in fields:
        n=sum(r.get(f,{}).get("n",0) for r in rows)
        hit=sum(r.get(f,{}).get("hits",0) for r in rows)
        total=sum(r.get(f,{}).get("nll",0.) for r in rows)
        if not math.isfinite(total) or not 0<=hit<=n:raise ValueError("teacher report")
        out[f]=dict(n=n,hits=hit,mean_nll=total/n if n else None)
    return out
