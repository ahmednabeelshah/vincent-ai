"""Separate disposable training arms. No path from this module into Engine defaults."""
import json
import os
from pathlib import Path
import time

import torch
from experiments.v9b_engine.resources import require,memory
from experiments.v9b_engine.workload import digest
from experiments.v9b_engine.workspace import Workspace
from experiments.v9b_round5.learning import objective
from .bench import fixture,extend
from .engine import Engine,Plan


def run(emit,arm):
    """Do not repeat selective replay. Hold arithmetic changes even after tiny drift."""
    from contextlib import nullcontext
    allowed = ('control','slab','slab_uncut','fused_adam')
    require(arm in allowed,'unregistered screen')
    m,_,rows = fixture(517,1.)
    widths = (64,160,256)
    e = Engine(m,Plan('experimental'),fixture=True)
    stats = []
    start = time.perf_counter()
    slab = Workspace(m,selective=False) if arm.startswith('slab') else None
    with e.session(), e.training() as w, (slab.active() if slab else nullcontext()):
        if arm=='fused_adam':
            w.opt = torch.optim.AdamW(m.parameters(),lr=1e-5,weight_decay=.01,foreach=False,fused=True)
        for width,row in zip(widths,rows):
            row = extend(row,width)
            if arm=='slab_uncut':
                from unittest.mock import patch
                def no_cuts(model,row,recipe,phase,cuts,reference):
                    return objective(model,row,recipe,phase,(),reference=False)
                with patch('experiments.v9b_round8.engine.objective',no_cuts):
                    res = w.update(row,audit=True)
            else:
                res = w.update(row,audit=True)
            stats.append(res)
    elapsed = time.perf_counter()-start
    path = Path(os.environ['RUNNER_TEMP'])/'r8-control.json'
    if arm=='control':
        with path.open('x') as f:
            json.dump(stats,f)
    oracle = json.loads(path.read_text())
    mismatches = [[k for k in a if a[k]!=b[k]] for a,b in zip(oracle,stats,strict=True)]
    emit('memory',arm=arm,widths=widths,seed=517,scale=1.,proof=digest(stats),
         reference=digest(oracle),mismatch=mismatches,exact=not any(mismatches),elapsed_s=elapsed,
         slab_bytes=slab.bytes if slab else 0,stages=e.clock.report()['stages'],**memory())
