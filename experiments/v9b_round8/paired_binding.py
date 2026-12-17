"""GitHub-only synthetic paired comparison. No private loader, labels or checkpoint."""
from contextlib import nullcontext
from tempfile import TemporaryDirectory
import time
import torch
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.resources import require,memory
from experiments.v9b_engine.workload import digest,tensors
from experiments.v9b_round5.curriculum import make_row
from experiments.v9b_round5.learning import layers
from experiments.v9b_round6.lineage import _rng
from experiments.v9b_round7_binding import binding
from .bench import fixture
from .boundary import cases
from .coordinator import balanced_stream
from .engine import Engine,Plan
from .reuse import identity


def run(seed,candidate):
    m,tok,_ = fixture(seed,.075)
    rows,panel = cases(tok)
    params = dict(m.named_parameters())
    def incorrect(i):
        # Each probe asks for a positive count. Zero is an incorrect synthetic foil.
        return make_row(tok,dict(id='r8-scratch-'+('iris','fern','reed')[i],
                        provenance=dict(split='train',source_kind='synthetic_reference'),
                        messages=[dict(role='user',content='R8 scratch parity '+str(i)+
                                       ' | '+(('iris','fern','reed')[i]+' ')*(6,16,26)[i]),
                                  dict(role='assistant',content='ANSWER: 0')]),256)
    pairs = [(r,incorrect(i)) for i,r in enumerate(rows)]
    mode = 'experimental' if candidate else 'reference'
    engine = Engine(m,Plan(mode),fixture=True)
    frozen = tensors(m.named_buffers())
    traces = []
    def grad():
        return tensors((n,p.grad) for n,p in params.items())
    with TemporaryDirectory() as tmp,engine.session():
        opt = Adam(m,3e-4,storage='paged',scratch=tmp)
        try:
            start = time.perf_counter()
            with (balanced_stream(engine) if candidate else nullcontext()) as trial:
                for i,(row,foil) in enumerate(pairs,1):
                    m.zero_grad(set_to_none=True)
                    loss,ce,detail = (trial(row,tok,foil) if trial else
                                      binding.objective(m,row,tok,'balanced',foil))
                    require(torch.isfinite(loss) and binding.layers is layers,'reference mutation')
                    loss.backward()
                    raw = grad()
                    norm = torch.nn.utils.clip_grad_norm_(list(params.values()),1.,
                                                         foreach=False,error_if_nonfinite=True)
                    clipped = grad()
                    changed = opt.step(list(params),audit=True)
                    require(len(opt.count)==len(params) and set(opt.count.values())=={i}
                            and tensors(m.named_buffers())==frozen,'clock or buffer drift')
                    traces.append(dict(raw=raw,clipped=clipped,updated=changed,order=row.key,
                        bits=tensors([('loss',loss),('ce',ce),('norm',norm),*detail.items()]),
                        weights=tensors(m.named_parameters()),moments=tensors(opt.items()),
                        clocks=digest(opt.count),rng=digest(_rng())))
            elapsed = time.perf_counter()-start
            if trial:
                try:
                    trial(rows[0],tok,pairs[0][1])
                except ValueError:
                    pass
                else:
                    raise AssertionError('leaked context')
        finally:
            opt.close()
    pin = identity(m,tok)
    logits = []
    def capture(mod,args,out):
        logits.append(tensors([('all',out['logits'])]))
    with Engine(m,Plan('reference'),fixture=True).session() as native,m.register_forward_hook(capture):
        results = native.evaluate(tok,panel,batch_size=3,max_new_tokens=64)
    require(identity(m,tok)==pin and logits,'invalid post-update output')
    return traces,digest([logits,results,_rng()]),elapsed


def compare(emit):
    for seed in (981,982):
        first = bool(seed%2==0)
        records = {arm:run(seed,arm) for arm in (first,not first)}
        control,other = records[False],records[True]
        diff = [[k for k in a if a[k]!=b[k]] for a,b in zip(control[0],other[0],strict=True)]
        match = not any(diff) and control[1]==other[1]
        emit('binding',seed=seed,scale=.075,candidate_first=first,steps=3,mode='balanced',lr=3e-4,
             native_audit_s=control[2],candidate_audit_s=other[2],differences=diff,
             generated_match=control[1]==other[1],matched=match,**memory())
        require(match,'objective parity failure')
