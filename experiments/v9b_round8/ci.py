"""Public-only entry. Never resolve a private checkpoint or dataset here."""
import json
import os
import time
from experiments.v9b_engine.resources import require
from experiments.v9b_round5.hardware import start


def emit(tag, **values):
    print("R8_JSON", json.dumps(dict(tag=tag, **values), allow_nan=False), flush=True)


def admit():
    require(os.getenv('GITHUB_REF') == 'refs/heads/research/round8-advanced-neural-engineering'
            and os.getenv('VINCENT_CPU_PROFILE') == 'github-public'
            and os.getenv('GITHUB_ACTIONS') == 'true', 'bounded public Actions only')
    begin = time.perf_counter()
    host = start(int(os.environ.get('R8_THREADS','0')))
    from .profile import hardware
    emit('host', admission=host, hardware=hardware(), setup=time.perf_counter()-begin,
         sha=os.environ['GITHUB_SHA'], run=os.environ['GITHUB_RUN_ID'], synthetic=True)


def kernels():
    import torch
    from .kernel import compiled
    from .profile import summary
    from experiments.v9b_r3.cpu_inference_acceleration import _numba_dequant
    gen = torch.Generator().manual_seed(812)
    with compiled() as (cpp, width, setup):
        variants = {'torch': lambda q,s: q.float()*s[:,None], 'numba': _numba_dequant()}
        for lane in (1, 8, 16):
            if lane <= width:
                variants['cpp'+str(lane)] = lambda q,s,l=lane: cpp(q,s,l)
        emit('cpp', compile_s=setup, lanes=width)
        for rows, cols in [(13,37),(128,1024),(1536,3072),(4096,4096)]:
            q = torch.randint(-128,128,(rows,cols),generator=gen,dtype=torch.int8)
            s = torch.randn(rows,generator=gen)
            ref = variants['torch'](q,s)
            for name, fn in variants.items():
                def once():
                    t = time.perf_counter()
                    out = fn(q,s)
                    return time.perf_counter()-t, out
                cold, out = once()
                require(torch.equal(out.view(torch.int32),ref.view(torch.int32)), 'kernel drift')
                del out
                samples = [once()[0] for _ in range(9)]
                emit('kernel', shape=[rows,cols], name=name, first_s=cold,
                     bitwise=True, **summary(samples))


def baseline():
    import torch
    from experiments.v9b_round5.fixture import synthetic
    from experiments.v9b_round5.learning import objective, ARMS
    from .profile import Timeline, operators
    clock = Timeline()
    with clock.span('fixture'):
        m,tok,data = synthetic(13, .06)
    with clock.span('optimizer_init'):
        opt = torch.optim.AdamW(m.parameters(),lr=1e-5,foreach=False,fused=False)
    for i,row in enumerate(data.current[:4]):
        with clock.span('clear'):
            opt.zero_grad(set_to_none=True)
        with clock.span('forward'):
            loss,_ = objective(m,row,ARMS['control'],i+row.phase,(0,1,2),reference=True)
        with clock.span('backward'):
            loss.backward()
        with clock.span('clip'):
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True)
        with clock.span('step'):
            opt.step()
    emit('baseline', seed=13, scale=.06, steps=4, **clock.report())
    emit('ops', rows=operators(lambda: m(torch.tensor([row.ids]))))


if __name__ == '__main__':
    admit()
    import sys
    if len(sys.argv)>1:
        if sys.argv[1]=="binding":
            from .paired_binding import compare
            compare(emit)
            raise SystemExit
        if sys.argv[1]=="scratch":
            from .test_cold_slab import screen
            screen(emit,sys.argv[2])
            raise SystemExit
        if sys.argv[1]=="rehearse":
            from .test_rehearsal import smoke
            smoke(emit)
            raise SystemExit
        if sys.argv[1]=="pressure":
            from .pressure import run
            run(emit,sys.argv[2])
            raise SystemExit
        if sys.argv[1]=="direct":
            from .phase2 import direct,summarize
            if len(sys.argv)==3:
                summarize(emit,sys.argv[2])
            else:
                direct(emit,sys.argv[2],sys.argv[3],int(sys.argv[4]))
            raise SystemExit
        if sys.argv[1]=="lifecycle":
            from .phase2 import lifecycle
            lifecycle(emit)
            raise SystemExit
        if sys.argv[1]=="limited":
            from .phase2 import limited
            limited(emit,sys.argv[2])
            raise SystemExit
        if sys.argv[1]=="combined":
            from .phase2 import combined
            combined(emit,sys.argv[2])
            raise SystemExit
        if sys.argv[1] in ("propagation","cold"):
            from .phase2 import propagation,cold
            {"propagation":propagation,"cold":cold}[sys.argv[1]](emit,sys.argv[2])
            raise SystemExit
        if sys.argv[1] == "first_pass":
            from .scale import first_pass
            first_pass(emit)
            raise SystemExit
        if sys.argv[1] == "memory":
            from .memory_screen import run
            run(emit,sys.argv[2])
            raise SystemExit
        from .scale import run,audit,decode,threads
        if sys.argv[1] in ('decode','threads'):
            (decode if sys.argv[1]=='decode' else threads)(emit)
            raise SystemExit
        (audit if sys.argv[1] in ("base","small","large") else run)(emit,sys.argv[1])
        raise SystemExit
    import unittest
    suite = unittest.defaultTestLoader.loadTestsFromNames([
        'experiments.v9b_round8.test_cold_slab',
        'experiments.v9b_round8.test_rehearsal',
        'experiments.v9b_round8.test_native','experiments.v9b_round8.test_engine','experiments.v9b_round8.test_properties',
        'experiments.v9b_round8.test_research','bridge.test_github_journal',
        'experiments.v9b_round6.test_protocol'])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    require(result.wasSuccessful() and result.testsRun>=53,'contract failure')
    from experiments.v9b_engine.resources import memory
    emit('contracts',tests=result.testsRun,**memory())
    from .scale import tuning
    tuning(emit)
