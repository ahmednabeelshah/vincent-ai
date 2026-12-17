"""Importable entry for separately admitted CPU notebooks, no remote submissions."""
import os
import sys
from importlib.metadata import version

from experiments.v9b_engine.resources import require
from experiments.v9b_round5.scope import require_fixture_scope


_worker = None

def bootstrap():
    """Run after pinned dependencies and interpreter restart in the admitted notebook."""
    require_fixture_scope(False)
    global _worker
    from .capacity import limits
    if _worker is not None:
        from .engine import compatible
        host = compatible()
        require(_worker==(os.getpid(),host["threads"],host["torch"]) and host["threads"]<=limits()["cores"],
                "worker changed")
        return dict(host,reused=True)
    require(not {'torch','numba'} & set(sys.modules),'fresh interpreter required')
    from experiments.v9b_r3.cpu_runtime import available_threads
    n = min(available_threads(4),limits()["cores"])
    os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS=str(n),MKL_NUM_THREADS=str(n),
                      NUMBA_THREADING_LAYER='workqueue',NUMBA_NUM_THREADS=str(n),
                      OPENBLAS_NUM_THREADS='1',OMP_MAX_ACTIVE_LEVELS='1',MKL_DYNAMIC='FALSE')
    for name,pin in [('torch','2.11.0+cpu'),('numpy','2.2.6'),('numba','0.61.2'),
                     ('llvmlite','0.44.0'),('safetensors','0.7.0'),('packaging','25.0')]:
        require(version(name)==pin,'CPU lock drift: '+name)
    import torch
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    from .engine import compatible
    host = compatible()
    _worker = (os.getpid(),host["threads"],host["torch"])
    return dict(host,reused=False)


def execute(model, tok, *, rows=(), tasks=(), guard, mode='exact', tuning=None,
            journal=None, expected=None, certificate=None, batch_size=3,
            max_new_tokens=64, fixture=False, compare=False, cache_bytes=0, evaluation_tuning=None,
            mirror=None, save_interval=None, adaptive_cap=None, expected_threads=None, direct=False):
    """No job submission. Caller verifies parent, split, private admission and schedule."""
    require_fixture_scope(fixture)
    from .engine import Engine,Plan
    from .tune import tuned_engine
    require(mode in ('reference','exact') and (rows or tasks),'unsupported notebook operation')
    require(type(direct) is bool and (not direct or (mode=='exact' and tuning is None
            and evaluation_tuning is None)), 'direct needs explicit exact plan')
    require(not rows or (journal is not None and expected is not None),'durable training required')
    require(tuning is None or (mode=='exact' and not cache_bytes),'contradictory plans')
    require(save_interval is None or type(save_interval) is int and save_interval>0,'checkpoint interval')
    require(mirror is None or (rows and mirror.log is journal and mirror.active),'mirror scope')
    if rows and tuning is not None:
        require(all(p.storage=='ram' for p in tuning.get('candidates') or []),'Lineage needs AdamW')
    guard()
    admission = None
    if adaptive_cap is not None or expected_threads is not None:
        from .capacity import plan
        require(adaptive_cap is None or (mode=="exact" and not cache_bytes
                and tuning is None and evaluation_tuning is None),"conflicting cache plans")
        admission = plan(model,ceiling=cache_bytes if adaptive_cap is None else adaptive_cap,
                         reserve=3072*1024**2,expected_threads=expected_threads)
        cache_bytes = admission["cache_bytes"]
    engine = (tuned_engine(model,config=tuning,fixture=fixture) if tuning is not None
              else Engine(model,Plan(mode,kernel='direct' if direct else 'torch',cache_bytes=cache_bytes),fixture=fixture))
    if evaluation_tuning is not None:
        require(tasks and not rows and mode=="exact" and not cache_bytes and tuning is None,
                "separate evaluation calibration required")
        from .tune import evaluation_plan
        selected, profile = evaluation_plan(model,tok,fixture=fixture,guard=guard,
                                            batch_size=batch_size,max_new_tokens=max_new_tokens,
                                            **evaluation_tuning)
        engine = Engine(model,selected,fixture=fixture)
        engine.info["tuning"] = dict(profile=profile["key"],hit=profile["hit"])
    if admission is not None:
        engine.info["capacity"] = admission
    saved = score = None
    with engine.session():
        if rows:
            from experiments.v9b_engine.workload import digest
            from dataclasses import asdict
            require(all(r.split=='train' for r in rows),'training split')
            with engine.training(journal=journal,expected=expected) as w:
                order = digest([])
                for r in rows[:w.step]:
                    order = digest([order,asdict(r)])
                require(w.step<len(rows) and order==w.progress['order'],'completed or changed trajectory')
                for row in rows[w.step:]:
                    guard()
                    w.update(row)
                    if w.step==len(rows) or (save_interval and w.step%save_interval==0):
                        guard()
                        with engine.clock.span('publication'):
                            saved = w.save() if mirror is None else mirror.save(w)
                if mirror is not None:
                    with engine.clock.span('transfer_wait'):
                        mirror.barrier()
        if tasks:
            guard()
            score = engine.evaluate(tok,tasks,guard=guard,certificate=certificate,compare=compare,
                                    batch_size=batch_size,max_new_tokens=max_new_tokens)
    return dict(receipt=engine.receipt(),checkpoint=saved,score=score)


def evaluate_panels(model,tok,panels,*,guard,adaptive_cap,expected_threads,
                    batch_size=3,max_new_tokens=64,fixture=False):
    """Share one frozen cache only. Never reuse previous outputs or omit a panel."""
    require_fixture_scope(fixture)
    from .capacity import plan,limits
    from .engine import Engine,Plan
    from experiments.v9b_engine.workload import tensors
    require(not model.training and all(not p.requires_grad for p in model.parameters()),
            'frozen evaluation parent required')
    guard()
    capacity = plan(model,ceiling=adaptive_cap,reserve=3072*1024**2,
                    expected_threads=expected_threads)
    engine = Engine(model,Plan(cache_bytes=capacity['cache_bytes']),fixture=fixture)
    engine.info['capacity'] = capacity
    scores = []
    before = tensors(model.state_dict().items())
    with engine.session():
        for tasks in panels:
            guard()
            require(limits()['cores']>=expected_threads,'CPU allocation changed')
            scores.append(engine.evaluate(tok,tasks,guard=guard,batch_size=batch_size,
                                          max_new_tokens=max_new_tokens))
    require(scores and before==tensors(model.state_dict().items()),'empty evaluation or mutation')
    return dict(receipt=engine.receipt(),scores=scores)
