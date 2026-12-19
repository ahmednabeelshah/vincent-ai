"""Training-only metadata planner; caller must independently admit rows.
No model, data discovery, evaluation feedback, or execution authorization.
"""
from dataclasses import dataclass
from hashlib import sha256
import re

VARIANTS={"funding":("funding.single","funding.notional_bps"),
          "margin":("margin.initial",),
          "pnl":("pnl.taker_fees","pnl.maker_taker"),
          "sizing":("sizing.fixed_fractional","sizing.with_fees")}
WIDTHS=(256,384,512)
HEX=re.compile(r"[0-9a-f]{64}")

@dataclass(frozen=True)
class Pair:
    identity:str
    prompt_identity:str
    family:str
    variant:str
    full_width:int
    compact_width:int

def plan(pairs,*,width_budget,seed=410):
    """Eight matched current/replay updates, two per family; seven variants.
    Select using immutable identity, variant and lengths only.
    The budget counts the sum of unpadded sequence widths per arm, not seconds.
    Insufficient data or budget returns HOLD; no truncation or domain fallback.
    """
    if type(width_budget) is not int or not 1<=width_budget<=8192 or type(seed) is not int:
        raise ValueError("bounded planning")
    pairs=list(pairs)
    if len(pairs)>30509:raise ValueError("pool bound")
    ids=set();prompts=set()
    for p in pairs:
        if (not isinstance(p,Pair) or not HEX.fullmatch(p.identity) or not HEX.fullmatch(p.prompt_identity)
            or p.family not in VARIANTS or p.variant not in VARIANTS[p.family]
            or any(type(w) is not int or not 1<=w<=512 for w in (p.full_width,p.compact_width))
            or p.identity in ids or p.prompt_identity in prompts):
            raise ValueError("unadmitted or duplicate metadata")
        ids.add(p.identity);prompts.add(p.prompt_identity)
    capacity={}
    for w in WIDTHS:
        groups={v:[] for variants in VARIANTS.values() for v in variants}
        for p in pairs:
            if max(p.full_width,p.compact_width)<=w:groups[p.variant].append(p)
        capacity[w]={v:len(g) for v,g in groups.items()}
        if any(len(groups[v])<(4 if family=="margin" else 2)
               for family,variants in VARIANTS.items() for v in variants):continue
        def key(p):
            return sha256(f"r7-next-variant:{seed}:{p.identity}".encode()).hexdigest()
        for g in groups.values():g.sort(key=key)
        by_family={}
        for family,variants in VARIANTS.items():
            if family=="margin":
                a,b,c,d=groups[variants[0]][:4];by_family[family]=[(a,c),(b,d)]
            else:
                by_family[family]=[(groups[v][0],groups[v][1]) for v in variants]
        schedule=[by_family[f][i] for i in range(2) for f in VARIANTS]
        full=sum(a.full_width+b.full_width for a,b in schedule)
        compact=sum(a.compact_width+b.full_width for a,b in schedule)
        if max(full,compact)>width_budget:
            return dict(status="HOLD_WIDTH_BUDGET",capacity=capacity,full_width_sum=full,compact_width_sum=compact),[]
        if len({p.identity for row in schedule for p in row})!=16:raise AssertionError("disjointness")
        return dict(status="PLAN_ONLY",width=w,capacity=capacity,updates=8,current_variants=7,
                    distinct_rows=16,full_width_sum=full,compact_width_sum=compact,
                    actual_model=False,promotion_allowed=False),schedule
    return dict(status="HOLD_VARIANT_CAPACITY",capacity=capacity),[]
