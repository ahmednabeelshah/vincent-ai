"""Fresh workers on the same public runner. Compare full audited continuation."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import time

from experiments.v9b_engine.resources import memory,require
from experiments.v9b_engine.workload import digest
from .engine import Engine,Plan
from .bench import fixture,extend
from .boundary import cases
from .stream import streaming


def run(emit,arm):
    seed = 1917
    choices = ('control','stream','eager','paged','hot128','hot384')
    require(arm in choices,'arm')
    m,tok,rows = fixture(seed,1.)
    probes,_ = cases(tok)
    widths = (96,128,192,128)
    cap = {'hot128':128,'hot384':384}.get(arm,0)*1024**2
    plan = Plan('reference') if arm=='control' else Plan('experimental',
        storage='hybrid' if cap else arm if arm in ('eager','paged') else 'ram',moment_bytes=cap)
    e = Engine(m,plan,fixture=True)
    trace,times = [],[]
    with TemporaryDirectory() as scratch:
        start = time.perf_counter()
        with e.session(),e.training(scratch=scratch) as worker:
            with (nullcontext() if arm=='control' else streaming(e,uncut=True)) as slab:
                for row,width in zip(rows,widths):
                    t = time.perf_counter()
                    trace.append(worker.update(extend(row,width)))
                    times.append(time.perf_counter()-t)
                elapsed = time.perf_counter()-start
                rss = memory()
                allocated = os.fstat(worker.opt.file.fileno()).st_blocks*512 if getattr(worker.opt,'file',None) else 0
                stages = {k:sum(v) for k,v in e.clock.events.items()}
                trace.append(worker.update(probes[-1],audit=True))
                require(slab is None or len(slab.checked)==len(slab.stamps),'partial stream')
    proof = digest(trace)
    path = Path(os.environ['RUNNER_TEMP'])/'pressure-proof'
    if arm=='control':
        with path.open('x') as f:
            f.write(proof)
    match = path.read_text()==proof
    emit('pressure',seed=seed,scale=1.,widths=widths,arm=arm,matched=match,proof=proof,
         seconds=elapsed,steps=times,stages=stages,updates_s=len(widths)/elapsed,tokens_s=sum(widths)/elapsed,
         audit_width=len(probes[-1].ids),scratch_bytes=allocated,moments=e.info.get('moments'),**rss)
    require(not cap or e.info["moments"]["hot_reads"]>0,"no resident reads")
    require(match,'numerical disagreement')
