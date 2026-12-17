"""Independent bounded public CPU arms. Same runner for comparisons, fresh workers per arm."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
import time

from experiments.v9b_engine.resources import require,memory,MIB
from experiments.v9b_engine.workload import digest,tensors
from .bench import fixture,extend
from .engine import Engine,Plan
from .stream import streaming


def paired(emit,name,arm,proof,**data):
    path = Path(os.environ['RUNNER_TEMP'])/('r8-'+name)
    if arm=='control':
        with path.open('x') as out:
            json.dump(proof,out)
    ref = json.loads(path.read_text())
    diff = [[k for k in a if a[k]!=b[k]] for a,b in zip(ref,proof,strict=True)]
    emit(name,arm=arm,matched=not any(diff),differences=diff,proof=digest(proof),**data)


def propagation(emit,arm):
    require(arm in ('control','stream','uncut'),'training arm')
    seed = 8128
    m,_,rows = fixture(seed,1.)
    widths = (80,192,288,128)
    e = Engine(m,Plan('reference' if arm=='control' else 'experimental'),fixture=True)
    proof,times = [],[]
    t = time.perf_counter()
    with e.session(), e.training() as w:
        ctx = nullcontext() if arm=='control' else streaming(e,uncut=arm=='uncut')
        with ctx as slab:
            setup = time.perf_counter()-t
            for width,row in zip(widths,rows):
                start = time.perf_counter()
                proof.append(w.update(extend(row,width),audit=True))
                times.append(time.perf_counter()-start)
            count = len(slab.checked) if slab else 0
            if slab:
                require(count==len(slab.stamps),'unexercised matrices')
    paired(emit,'propagation',arm,proof,widths=widths,seed=seed,scale=1.,setup_s=setup,
           checked=count,audited_s=times,profile=e.clock.report())


def cold(emit,arm):
    """Fresh model, fresh input, full logits and output proof, no KV or previous answer."""
    from .notebook import execute
    require(arm in ('control','full'),'cold arm')
    m,tok,_ = fixture(728,1.)
    m.eval().requires_grad_(False)
    tasks = [dict(id=0,prompt='Compute sixty plus six.',expected='66')]
    trace = []
    def inspect(module,args,out):
        trace.append(tensors([('logits',out['logits'])]))
    with m.register_forward_hook(inspect):
        t = time.perf_counter()
        r = execute(m,tok,tasks=tasks,guard=lambda:None,fixture=True,batch_size=1,
                    mode='reference' if arm=='control' else 'exact',
                    cache_bytes=0 if arm=='control' else 2048*MIB)
        elapsed = time.perf_counter()-t
    info,score = r['receipt'],r['score']
    require(trace and info['generations'][0]['path']=='reference','native path required')
    if arm=='full':
        require(info['weights']['hits']>0,'no matrix reuse')
    paired(emit,'cold',arm,[dict(logits=digest(trace),answers=digest(score['outputs']),
           grade=digest(score['bits']))],seed=728,scale=1.,tokens=len(trace),seconds=elapsed,
           tokens_s=len(trace)/elapsed,profile=info)


def combined(emit,arm):
    """Time a non-audited run separately from an audited continuation."""
    require(arm in ('control','uncut','hybrid'),'arm')
    seed = 4841
    widths = (128,128,128,128)
    m,_,rows = fixture(seed,1.)
    e = Engine(m,Plan('reference' if arm=='control' else 'experimental'),fixture=True)
    times,trace = [],[]
    t = time.perf_counter()
    with e.session(), e.training() as w:
        ctx = nullcontext() if arm=='control' else streaming(
            e,uncut=True,cache_bytes=192*MIB if arm=='hybrid' else 0)
        with ctx as slab:
            for width,row in zip(widths,rows):
                start = time.perf_counter()
                trace.append(w.update(extend(row,width)))
                times.append(time.perf_counter()-start)
            total = time.perf_counter()-t
            measured = e.clock.report()
            tail = w.update(extend(rows[4],256),audit=True)
            trace.append(tail)
    paired(emit,'combined',arm,trace,seed=seed,widths=widths,times=times,total=total,
           updates_s=len(times)/total,tokens_s=sum(widths)/total,profile=measured,
           cache_bytes=slab.cached_bytes if slab else 0,hits=slab.hits if slab else 0,
           audit_width=256,scale=1.)
