"""Synthetic native graph comparisons. Separate audit from timed samples."""
from dataclasses import replace
import random
import tempfile
import time
import numpy as np
import torch

from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_engine.resources import require, MIB, memory
from experiments.v9b_engine.workload import digest, tensors
from .engine import Engine,Plan
from .profile import summary


def fixture(seed,scale=.06):
    random.seed(seed)
    np.random.seed(seed)
    model,tok,pools = synthetic(seed,scale)
    return model,tok,pools.current


def extend(row,width):
    pad = width-len(row.ids)
    require(pad >= 0, 'row length')
    return replace(row,ids=row.ids[:2]+(38,)*pad+row.ids[2:],prompt=row.prompt+pad,
                   answer=row.answer+pad,end=row.end+pad)


def train(seed,plan,scale=.06,audit=True):
    with tempfile.TemporaryDirectory() as tmp:
        m,_,rows = fixture(seed,scale)
        widths = [40,111,256] if audit else [128]*6
        work = [extend(r,w) for r,w in zip(rows,widths)]
        run = Engine(m,plan,fixture=True)
        before = time.perf_counter()
        results,times = [],[]
        with run.session(),run.training(scratch=tmp) as student:
            for row in work:
                t = time.perf_counter()
                results.append(student.update(row,audit=audit))
                times.append(time.perf_counter()-t)
        elapsed = time.perf_counter()-before
        proof = digest([results,tensors(m.state_dict().items()),student.progress])
        return dict(proof=proof,seed=seed,scale=scale,widths=widths,audit=audit,
                    wall_s=elapsed,first_s=times[0],warm=summary(times[1:]),
                    updates_s=len(times)/elapsed,tokens_s=sum(widths)/elapsed,
                    weights=run.info['weights'], peak_rss=memory()['peak_rss'])


def compare(emit):
    plans = dict(native=Plan('reference'),cache=Plan(cache_bytes=256*MIB),
                 cpp=Plan(kernel='cpp'),numba=Plan(kernel='numba'),paged=Plan(storage='paged'))
    for seed in (13,47):
        for name,plan in plans.items():
            row = train(seed,plan)
            if name == 'native':
                oracle = row['proof']
            emit('training',name=name,exact=row['proof']==oracle,**row)
            require(row['proof']==oracle,'training drift: '+name)
            if name in ('cpp','numba'):
                require(row['weights']['verified'] > 0,'silent kernel fallback')
    for name in ('native','cache','cpp','numba','paged'):
        row = train(31,plans[name],.18,False)
        if name == 'native':
            oracle = row['proof']
        emit('throughput',name=name,exact=row['proof']==oracle,**row)
        require(row['proof']==oracle,'endpoint drift')


def evaluate(emit):
    for seed in (13,47):
        m,tok,_ = fixture(seed)
        tasks = [dict(id=i,prompt='a'*(i+1)+'+1?',expected=str(i+1)) for i in range(6)]
        cert = None
        for name,plan in [('native',Plan('reference')),('kv',Plan(wave=6)),
                          ('cached_kv',Plan(cache_bytes=256*MIB,wave=6))]:
            engine = Engine(m,plan,fixture=True)
            with engine.session():
                times = []
                for _ in range(3):
                    t = time.perf_counter()
                    result = engine.evaluate(tok,tasks,certificate=cert)
                    times.append(time.perf_counter()-t)
                    if cert is None:
                        expected = result
                        cert = result['certificate']
                    require(result == expected, 'generation or grade drift')
                detail = engine.info['generations'][-1]
                if name != 'native':
                    require(detail['path']=='incremental' and detail['verified'], 'inactive KV')
                n = sum(len(r['generated_ids']) for r in result['outputs'])
                timing = summary(times)
                emit('evaluation',name=name,seed=seed,detail=detail,exact=True,tokens=n,
                     tokens_s=n/timing['median_s'],first_s=times[0],**timing)
