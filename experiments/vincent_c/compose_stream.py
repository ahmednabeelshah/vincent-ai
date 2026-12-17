"""C full-weight heterogeneous composition fixture, no real model claims.
All 27 independent tiny two-layer networks and their bridges are trainable.
Reference retains all peers; streamed arm reloads one complete peer at a time.
Both implement the same scalar joint objective with exact FP64 arithmetic.
"""
import hashlib
import json
import math
import random
import struct
import tempfile
from pathlib import Path

N = 27
D = 4
LR = 0.025

def spec(i):
    return 5+i%7, 2+i%4

def nparams(i):
    h,o=spec(i)
    return h*D+h+o*h+o+o+1

def encode(p):
    return struct.pack("<"+"d"*len(p),*p)

def digest(p):
    return hashlib.sha256(encode(p)).hexdigest()

def init(i,rng):
    return [rng.uniform(-0.3,0.3) for _ in range(nparams(i)-1)]+[1.0/N]

def forward(i,p,x):
    h,o=spec(i)
    a=[math.tanh(sum(p[j*D+k]*x[k] for k in range(D))+p[h*D+j]) for j in range(h)]
    base=h*D+h
    b=[math.tanh(sum(p[base+j*h+k]*a[k] for k in range(h))+p[base+o*h+j]) for j in range(o)]
    bridge=base+o*h+o
    z=sum(p[bridge+j]*b[j] for j in range(o))
    return p[-1]*z,(a,b,z)

def grad(i,p,x,cache,error):
    h,o=spec(i)
    a,b,z=cache
    base=h*D+h
    bridge=base+o*h+o
    g=[0.0]*len(p)
    g[-1]=error*z
    db=[error*p[-1]*p[bridge+j]*(1-b[j]*b[j]) for j in range(o)]
    for j in range(o):
        g[bridge+j]=error*p[-1]*b[j]
        g[base+o*h+j]=db[j]
        for k in range(h):
            g[base+j*h+k]=db[j]*a[k]
    for k in range(h):
        da=sum(db[j]*p[base+j*h+k] for j in range(o))*(1-a[k]*a[k])
        g[h*D+k]=da
        for j in range(D):
            g[k*D+j]=da*x[j]
    return g

class Memory:
    def __init__(self,initial):
        self.p=[list(row) for row in initial]
    def read(self,i):
        return self.p[i]
    def write(self,i,p):
        self.p[i]=p

class Scratch:
    def __init__(self,root,initial):
        self.root=Path(root)
        self.hashes={}
        self.read_bytes=self.write_bytes=0
        for i,p in enumerate(initial):
            self.write(i,p)
    def read(self,i):
        raw=(self.root/str(i)).read_bytes()
        self.read_bytes+=len(raw)
        if len(raw)!=8*nparams(i) or hashlib.sha256(raw).hexdigest()!=self.hashes[i]:
            raise ValueError("peer corruption")
        return list(struct.unpack("<"+"d"*nparams(i),raw))
    def write(self,i,p):
        raw=encode(p)
        if len(raw)!=8*nparams(i) or not all(math.isfinite(v) for v in p):
            raise ValueError("invalid full peer")
        tmp=self.root/(str(i)+".tmp")
        with tmp.open("xb") as f:
            f.write(raw)
        tmp.replace(self.root/str(i))
        self.hashes[i]=hashlib.sha256(raw).hexdigest()
        self.write_bytes+=len(raw)

def step(store,x,y,retain):
    values=[]
    cached=[]
    for i in range(N):
        p=store.read(i)
        v,c=forward(i,p,x)
        values.append(v)
        if retain:
            cached.append(c)
    # Immutable joint loss residual captured before any model update.
    pred=sum(values)
    error=pred-y
    hashes=[]
    changed=nonzero=0
    for i in range(N):
        p=store.read(i)
        c=cached[i] if retain else forward(i,p,x)[1]
        g=grad(i,p,x,c,error)
        q=[w-LR*dw for w,dw in zip(p,g)]
        if not all(math.isfinite(v) for v in q+g):
            raise ValueError("nonfinite training")
        changed+=sum(a!=b for a,b in zip(p,q))
        nonzero+=sum(v!=0 for v in g)
        hashes.append((digest(g),digest(q)))
        store.write(i,q)
    return pred,0.5*error*error,hashes,changed,nonzero

def finite_difference():
    rng=random.Random(21)
    p=init(0,rng)
    x=[0.2,-0.7,0.4,0.9]
    y=0.4
    pred,c=forward(0,p,x)
    g=grad(0,p,x,c,pred-y)
    maxerr=0.0
    for j in range(len(p)):
        a=p[:];b=p[:]
        a[j]+=1e-5;b[j]-=1e-5
        la=0.5*(forward(0,a,x)[0]-y)**2
        lb=0.5*(forward(0,b,x)[0]-y)**2
        maxerr=max(maxerr,abs((la-lb)/2e-5-g[j]))
    if maxerr>1e-8:
        raise AssertionError("gradient check")
    return maxerr

def experiment(seed,steps=8):
    rng=random.Random(seed)
    initial=[init(i,rng) for i in range(N)]
    params=sum(map(len,initial))
    initial_hashes=[digest(p) for p in initial]
    ref=Memory(initial)
    rows=[([rng.uniform(-1,1) for _ in range(D)],rng.uniform(-0.8,0.8)) for _ in range(steps)]
    changed=[]
    nonzero=[]
    with tempfile.TemporaryDirectory() as tmp:
        stream=Scratch(tmp,initial)
        assert [digest(stream.read(i)) for i in range(N)]==initial_hashes
        for x,y in rows:
            a=step(ref,x,y,True)
            b=step(stream,x,y,False)
            assert a==b,"gradient/loss/weight parity failure"
            changed.append(b[3]);nonzero.append(b[4])
        assert [digest(stream.read(i)) for i in range(N)]==[digest(ref.read(i)) for i in range(N)]
        assert [digest(p) for p in initial]==initial_hashes
        assert all(c==params for c in changed+nonzero),"fixture disconnected"
        return {"seed":seed,"source_peers":N,"all_parameters":params,"steps":steps,
                "exact_step_parity":True,"all_parameters_updated_each_step":True,
                "initial_unchanged":True,"scratch_read_bytes":stream.read_bytes,
                "scratch_write_bytes":stream.write_bytes,
                "logical_weight_bytes_resident_reference":params*8,
                "logical_weight_bytes_per_peer_max":max(map(len,initial))*8,
                "rss_measured":False,"actual_source_model":False}

if __name__=="__main__":
    print(json.dumps({"fixture":True,"actual_source_model":False,
          "finite_difference_max_error":finite_difference(),
          "runs":[experiment(s) for s in (13,29,47)]},sort_keys=True))
