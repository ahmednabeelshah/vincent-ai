"""Full-width random public peer matrices. Fresh worker per timed configuration."""
from dataclasses import asdict
import os
import time
import torch

from experiments.v9b_engine.resources import MIB,require,memory
from experiments.v9b_engine.workload import digest,tensors
from experiments.v9b_r3.cpu_inference_bench import inventory
from .bench import extend,fixture
from .engine import Engine, Plan
from .profile import Timeline,summary


def run(emit,arm):
    clock = Timeline()
    with clock.span('prepare'):
        m,tok,rows = fixture(831,1.)
        info = inventory(m)
        require(info['int8_elements']==518578176,'unexpected matrix inventory')
        work = [extend(r,128) for r in rows[:3]]
    plan = {'native':Plan('reference'),'cache':Plan(cache_bytes=2048*MIB),
            'hybrid':Plan(kernel='cpp',min_elements=1024**2,cache_bytes=512*MIB)}[arm]
    e = Engine(m,plan,fixture=True)
    t = time.perf_counter()
    times,losses = [],[]
    with e.session(),e.training() as w:
        for row in work:
            start = time.perf_counter()
            losses.append(w.update(row))
            times.append(time.perf_counter()-start)
        elapsed = time.perf_counter()-t
        with clock.span('final_proof'):
            proof = digest([losses,w.progress,tensors(m.state_dict().items()),
                            tensors((n+'.'+k,v) for n,p in w.params.items()
                                    for k,v in w.opt.state[p].items()),tensors([('rng',torch.get_rng_state())])])
    row = dict(name=arm,seed=831,scale=1.,matrix_elements=info['int8_elements'],
               proof=proof,wall_s=elapsed,cold_s=times[0],warm=summary(times[1:]),
               updates_s=3/elapsed,tokens_s=384/elapsed,weights=e.info['weights'],
               process=clock.report(),stages=e.clock.report()['stages'])
    emit('scale',**row)
    path = os.path.join(os.environ['RUNNER_TEMP'],'r8-public-proof')
    if arm=='native':
        with open(path,'x') as f:
            f.write(proof)
    else:
        with open(path) as f:
            require(proof == f.read(),'full width training drift')
        require(e.info['weights']['hits']>0,'no cache coverage')


def tuning(emit):
    from .tune import autotune
    from experiments.v9b_round6.lineage import _rng
    def factory():
        m,_,rows = fixture(419,.09)
        return m,rows[:3]
    opts = dict(workload=digest(['fixture',419,.09,3]),source=os.environ['GITHUB_SHA'],
                horizon=8,cache={},fixture=True,candidates=[
                    Plan(cache_bytes=128*MIB),Plan(kernel='numba')])
    before = digest(_rng())
    p,report = autotune(factory,**opts)
    q,again = autotune(None,**opts)
    require(before == digest(_rng()) and again['hit'] and p==q,'unstable profile')
    emit('tuning',choice=asdict(p),reused=True,**report)


def audit(emit,arm):
    """Every raw/clipped gradient, objective, RNG, moment and parameter, every step."""
    m,_,rows = fixture(941,1.)
    plan = {'base':Plan('reference'),'small':Plan(cache_bytes=512*MIB),
            'large':Plan(cache_bytes=2048*MIB)}[arm]
    e = Engine(m,plan,fixture=True)
    elapsed,proofs = [],[]
    widths = (96,192,320)
    with e.session(),e.training() as w:
        for row,width in zip(rows,widths):
            before = time.perf_counter()
            proofs.append(digest(w.update(extend(row,width),audit=True)))
            elapsed.append(time.perf_counter()-before)
    path = os.path.join(os.environ['RUNNER_TEMP'],'r8-audit')
    if arm=='base':
        with open(path,'x') as f:
            f.write(digest(proofs))
    else:
        with open(path) as f:
            require(f.read()==digest(proofs),'full-width gradient drift')
        require(e.info['weights']['hits']>0,'no cache coverage')
    emit('large_parity',name=arm,seed=941,scale=1.,step_proofs=proofs,widths=widths,
         audited_step_s=elapsed,weights=e.info['weights'],**e.clock.report())


def decode(emit):
    """One fixed six-question synthetic panel. All three paths get the full budget."""
    from .notebook import execute
    m,tok,_ = fixture(1283,1.)
    tasks = [dict(id=i,prompt=f'Compute {i} plus {i+1}.'+' Show work.'*(i%3),expected=str(2*i+1))
             for i in range(6)]
    cert = None
    for arm,cache in [('reference',0),('kv',0),('cache_kv',2048*MIB)]:
        start = time.perf_counter()
        r = execute(m,tok,tasks=tasks,fixture=True,guard=lambda:None,certificate=cert,
                    mode='reference' if arm=='reference' else 'exact',cache_bytes=cache)
        elapsed = time.perf_counter()-start
        score = r['score']
        if cert is None:
            cert = score['certificate']
            oracle = score
        require(score==oracle,'full width decode drift')
        detail = r['receipt']['generations'][-1]
        require(arm=='reference' or detail.get('verified'),'incremental path inactive')
        n = sum(len(o['generated_ids']) for o in score['outputs'])
        emit('full_decode',arm=arm,seed=1283,scale=1.,cases=len(tasks),tokens=n,tokens_s=n/elapsed,
             seconds=elapsed,output_digest=cert['tokens_text'],grade_digest=digest(score['bits']),
             exact=True,path=detail,weights=r['receipt']['weights'],cost=r['receipt']['performance'])


def threads(emit):
    """Compare independent workers before considering any cross-thread profile."""
    m,_,rows = fixture(919,.13)
    e = Engine(m,Plan(cache_bytes=128*MIB),fixture=True)
    trace = []
    with e.session(), e.training() as w:
        for row in rows[:3]:
            trace.append(w.update(extend(row,192),audit=True))
    emit('thread_probe',threads=torch.get_num_threads(),proof=digest(trace),
         seed=919,scale=.13,cost=e.clock.report())


def first_pass(emit):
    """No KV, no oracle in the candidate. Digest all native forward logits in both arms."""
    from .notebook import execute
    for seed in (907,911):
        m,tok,_ = fixture(seed,.25)
        m.eval().requires_grad_(False)
        tasks = [dict(id=i,prompt=f'{i+1} minus {i}?'+(' Explain.'*i),expected='1') for i in range(3)]
        reference = None
        order = ('reference','cached') if seed==907 else ('cached','reference')
        for arm in order:
            trace = []
            def collect(module,args,out):
                trace.append(tensors([('logits',out['logits'])]))
            with m.register_forward_hook(collect):
                start = time.perf_counter()
                result = execute(m,tok,tasks=tasks,fixture=True,guard=lambda:None,
                                 mode='reference' if arm=='reference' else 'exact',
                                 cache_bytes=0 if arm=='reference' else 256*MIB)
                elapsed = time.perf_counter()-start
            score,info = result['score'],result['receipt']
            proof = digest([trace,score])
            if reference is None:
                reference = proof
            require(trace and reference==proof and info['generations'][0]['path']=='reference',
                    'first pass logits or outputs diverged')
            if arm=='cached':
                require(info['weights']['hits']>0,'cold cache inactive')
            emit('first_pass',seed=seed,scale=.25,name=arm,proof=proof,forwards=len(trace),
                 tokens=sum(len(r['generated_ids']) for r in score['outputs']),
                 seconds=elapsed,weights=info['weights'],cost=info['performance'])
