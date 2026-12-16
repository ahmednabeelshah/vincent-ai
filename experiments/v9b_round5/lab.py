"""Reproducible CPU engineering experiments. No private inputs or promotion."""
import argparse
import json
import tempfile
import time
from pathlib import Path

from .hardware import start


def experiment(args):
    from .fixture import synthetic
    from .continuous import drive, Run, Stage, Policy, inspect, source_digest
    from .diagnostics import probe, paired
    from .hardware import session, memory
    from .learning import ARMS, update, tensors
    from experiments.v9b_engine.workload import digest
    import torch

    doc = dict(synthetic=True, promoted=False, source=source_digest(), experiment=args.mode)
    if args.mode == 'sustain':
        cfg = Run((Stage(250,1,1e-8,1e-8), Stage(250,2,1e-8,1e-8),
                   Stage(500,3,1e-8,1e-9)), 'joint', 250, budget=3)
        # Tiny rates isolate continuity from instability. A regression still stops the run.
        with tempfile.TemporaryDirectory() as root:
            doc['passes'] = []
            for stop in (500,1000):
                m,tok,data = synthetic()
                result = drive(m,tok,data,cfg,root,policy=Policy('native',micro=1),
                               until=stop,seconds=900)
                doc['passes'].append(result)
                if result['completed'] != stop:
                    break
                del m
    elif args.mode == 'probe':
        m,tok,data = synthetic()
        doc['diagnostics'] = probe(m,data.dev[0],pairs=3)
    elif args.mode == 'size':
        from experiments.v9b_engine.workload import fixture
        from .hardware import admit
        _,tok,data = synthetic()
        m,info = fixture(1.)
        doc.update(inventory=info, elements=sum(p.numel() for p in m.parameters()),
                   buffers=len(list(m.buffers())), state=len(m.state_dict()))
        before = tensors(m.named_buffers())
        with tempfile.TemporaryDirectory() as root, session(
                m,Policy(args.backend,(0,1,2),'paged',micro=1),root) as tr:
            doc['backend'] = args.backend
            doc['admission'] = admit(tr,20,root)
            doc['step'] = update(tr,data.current[:1],data.replay[:1],ARMS['joint'],1e-5,audit=True)
        doc['buffers_equal'] = before == tensors(m.named_buffers())
    elif args.mode == 'speed':
        from .performance import calibrate
        doc['screen'] = calibrate(lambda:synthetic(args.seed,args.scale),args.threads,
                                  repeats=args.repeats,horizon=args.horizon)
    else:
        cfg = Run((Stage(8,1,.0005,.0003),Stage(8,2,.0003,.0002),
                   Stage(8,3,.0002,.0001)), 'control', 8, budget=3, adaptive=False)
        doc['trials'] = []
        for seed in (13,29,47):
            m,tok,data = synthetic(seed)
            frozen = tensors(m.named_buffers())
            pol = Policy('native',micro=1)
            with session(m,pol,None) as tr:
                for i in range(12):
                    update(tr,[data.replay[i]],[data.replay[i+2]],ARMS['control'],.001)
            base = {k:p.detach().clone() for k,p in m.named_parameters()}
            parent = inspect(m,tok,data,cfg,lambda:None,None)
            from .curriculum import stage_at
            order = []
            for step in range(cfg.total):
                stage,level,lr = stage_at(cfg.stages,step)
                order.append((*data.sample(seed,step,level,cfg.counts,{}),lr))
            trial = dict(seed=seed,parent=parent, arms={}, sample_hash=digest(
                [[a[0].key,b[0].key,lr] for a,b,lr in order]))
            for name,recipe in ARMS.items():
                m.load_state_dict(base,strict=False)
                tic = time.perf_counter()
                with session(m,pol,None) as tr:
                    conflicts = projected = total = 0
                    for a,b,lr in order:
                        row = update(tr,a,b,recipe,lr)
                        for group in row['groups'].values():
                            conflicts += group['before'] < 0
                            projected += group['projected']
                            total += 1
                    assert tr.completed == cfg.total
                elapsed = time.perf_counter()-tic
                assert tensors(m.named_buffers()) == frozen
                scores = inspect(m,tok,data,cfg,lambda:None,None)
                trial['arms'][name] = dict(scores=scores, seconds=elapsed, steps=cfg.total,
                        negative=conflicts,projected=projected,comparisons=total,
                        vs_parent={k:paired(parent[k],scores[k]) for k in parent})
            for arm in trial['arms'].values():
                arm['vs_control'] = {k:paired(trial['arms']['control']['scores'][k],
                                             arm['scores'][k]) for k in parent}
            doc['trials'].append(trial)
    doc['memory'] = memory()
    return doc


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['compare','size','sustain','probe','speed'])
    parser.add_argument('--backend',choices=['native','workspace'],default='workspace')
    parser.add_argument('--threads',type=int,default=1)
    parser.add_argument('--seed',type=int,default=13)
    parser.add_argument('--scale',type=float,default=.03)
    parser.add_argument('--horizon',type=int,default=1000)
    parser.add_argument('--repeats',type=int,default=3)
    args = parser.parse_args()
    started = time.monotonic()
    preflight = start(args.threads)
    report = experiment(args)
    report.update(preflight=preflight, wall=time.monotonic()-started)
    print(json.dumps(report,indent=2,allow_nan=False))
