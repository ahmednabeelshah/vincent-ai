"""Measured, exact CPU acceleration for conditional token ranking and file hashing."""
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median

def _elapsed(fn, repeats=3):
    values=[]
    for _ in range(repeats):
        t=time.perf_counter()
        result=fn()
        values.append(time.perf_counter()-t)
    return result, median(values)

def file_sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()

def verified_hashes(paths, threads):
    """Choose bounded independent I/O workers using an exact sample of these files."""
    paths=list(paths)
    if not paths: return [],{"workers":0}
    workers=min(4,threads,len(paths))
    def prefix(p):
        with Path(p).open("rb") as f:
            return hashlib.sha256(f.read(1024*1024)).hexdigest()
    sample=sorted(paths,key=lambda p:p.stat().st_size,reverse=True)[:workers]
    base,serial=_elapsed(lambda:[prefix(p) for p in sample],2)
    report={"workers":1,"serial_probe_seconds":serial,"parallel_probe_seconds":None}
    if workers>1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            result,parallel=_elapsed(lambda:list(pool.map(prefix,sample)),2)
            report["parallel_probe_seconds"]=parallel
            if result==base and parallel<serial*0.9:
                report["workers"]=workers
                return list(pool.map(file_sha,paths)),report
    return [file_sha(p) for p in paths],report

def rank_kernels(threads):
    import numpy as np
    import torch
    import numba
    numba.set_num_threads(max(1,min(threads,numba.config.NUMBA_NUM_THREADS)))
    def torch_rank(l,t):
        return (l>l.gather(1,t[:,None])).sum(1)+1
    def numpy_rank(l,t):
        a=l.detach().numpy()
        y=t.detach().numpy()
        return torch.from_numpy(np.count_nonzero(a>a[np.arange(len(y)),y,None],axis=1)+1)
    @numba.njit(fastmath=False)
    def serial_rank(a,y):
        out=np.ones(len(y),dtype=np.int64)
        for i in range(len(y)):
            v=a[i,y[i]]
            for j in range(a.shape[1]):
                if a[i,j]>v: out[i]+=1
        return out
    @numba.njit(parallel=True,fastmath=False)
    def parallel_rank(a,y):
        out=np.ones(len(y),dtype=np.int64)
        for i in numba.prange(len(y)):
            v=a[i,y[i]]
            n=1
            for j in range(a.shape[1]):
                if a[i,j]>v: n+=1
            out[i]=n
        return out
    def wrap(fn):
        return lambda l,t:torch.from_numpy(fn(l.detach().contiguous().numpy(),t.detach().contiguous().numpy()))
    methods={"torch_eager":torch_rank,"numpy":numpy_rank,"numba_jit":wrap(serial_rank),"numba_parallel":wrap(parallel_rank)}
    try:
        methods["torch_jit"]=torch.jit.trace(torch_rank,(torch.zeros((3,8)),torch.zeros(3,dtype=torch.long)),check_trace=True)
    except Exception:
        pass
    return methods

def select_rank_kernel(logits,target,threads,expected_calls=700):
    """Compare genuine rank operations; never approximate log-probabilities."""
    import torch
    methods=rank_kernels(threads)
    ref=methods["torch_eager"](logits,target)
    report={}
    best="torch_eager"
    best_cost=float("inf")
    for name,fn in methods.items():
        try:
            t=time.perf_counter()
            first=fn(logits,target)
            cold=time.perf_counter()-t
            output,warm=_elapsed(lambda:fn(logits,target),5)
            exact=bool(torch.equal(ref,first) and torch.equal(ref,output))
            cost=cold+expected_calls*warm
            report[name]={"exact":exact,"cold_seconds":cold,"warm_seconds":warm,"projected_seconds":cost}
            if exact and cost<best_cost:
                best,best_cost=name,cost
        except Exception as exc:
            report[name]={"exact":False,"error_class":type(exc).__name__}
    checked=set()
    def verified(l,t):
        # Each new tensor shape is checked against the reference once.
        # All kernels implement the same exact integer count on finite FP32.
        if best=="torch_eager":
            return methods[best](l,t)
        shape=(tuple(l.shape),l.dtype,tuple(t.shape),l.is_contiguous())
        try:
            candidate=methods[best](l,t)
            if shape not in checked:
                reference=methods["torch_eager"](l,t)
                if not torch.equal(candidate,reference):
                    return reference
                checked.add(shape)
            return candidate
        except Exception:
            return methods["torch_eager"](l,t)
    report["selected"]=best
    report["shape_parity_guard"]=True
    return verified,report
