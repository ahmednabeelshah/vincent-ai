"""Unified mode contract: canonical scalar fixture, not actual V9B engine."""
from dataclasses import dataclass
import math
import hashlib
import json

@dataclass(frozen=True)
class Tensor:
    name:str
    size:int
    fast:bool

def scope(inventory,mode,selected=()):
    inv={t.name:t for t in inventory}
    if len(inv)!=len(inventory) or not inv or any(type(t.size)!=int or t.size<=0 for t in inventory):
        raise ValueError("invalid canonical inventory")
    if mode=="fast":names={t.name for t in inventory if t.fast}
    elif mode=="full":names=set(inv)
    elif mode=="adaptive":
        names=set(selected)
        if not names or not names<=set(inv):raise ValueError("invalid adaptive scope")
    else:raise ValueError("invalid mode")
    if not names:raise ValueError("empty scope")
    return tuple(sorted(names))

def adam_step(state,grads,active,lr=.001):
    """Functional reference. Inactive weights, moments, clocks unchanged."""
    if set(grads)!=set(active) or not set(active)<=set(state):
        raise ValueError("gradient coverage")
    if not math.isfinite(lr) or lr<=0:raise ValueError("rate")
    out=dict(state)
    for name in sorted(active):
        w,m,v,t=state[name]
        g=grads[name]
        if type(t)!=int or t<0 or v<0 or not all(math.isfinite(x) for x in (w,m,v,g)):raise ValueError("state")
        t+=1
        m=.9*m+.1*g
        v=.999*v+.001*g*g
        w-=lr*(m/(1-.9**t))/(math.sqrt(v/(1-.999**t))+1e-8)
        if not all(math.isfinite(x) for x in (w,m,v)):raise ValueError("nonfinite")
        out[name]=(w,m,v,t)
    return out

def snapshot(state):
    raw=json.dumps(state,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return raw,hashlib.sha256(raw).hexdigest()

def restore(raw,digest):
    if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError("checkpoint hash")
    return {k:tuple(v) for k,v in json.loads(raw).items()}
