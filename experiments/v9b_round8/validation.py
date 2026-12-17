"""Disposable controlled comparison. No authorization, network or submission logic."""
from contextlib import nullcontext
import gc
import time

import torch
from experiments.v9b_engine.resources import require,MIB
from experiments.v9b_engine.workload import digest,tensors
from experiments.v9b_round5.scope import require_fixture_scope
from experiments.v9b_round6.lineage import _rng,_restore_rng
from .engine import Engine,Plan
from .stream import streaming
from .reuse import identity as runtime_identity


def compare(factory,rows,tasks,*,guard,fixture=False,batch_size=3,max_new_tokens=64,
            cache_bytes=0,study='stream'):
    """Caller supplies a fresh student factory, validated rows, entire public/development panel.
    Never return text, hashes, tasks or per-example records from this aggregate.
    """
    require_fixture_scope(fixture)
    require(study in ('stream','cache') and 1<=len(rows)<=8 and tasks and
            all(r.split=='train' for r in rows),'study boundary')
    require(0<=cache_bytes<=2048*MIB and (study=='cache' or cache_bytes==0),'study cap')
    original = _rng()

    def run(candidate):
        guard()
        _restore_rng(original)
        started = time.perf_counter()
        model,tok = factory()
        parent = runtime_identity(model,tok)
        frozen = tensors(model.named_buffers())
        creation = time.perf_counter()-started
        trial = candidate and study=='stream'
        p = (Plan('experimental') if trial else Plan(cache_bytes=cache_bytes)
             if candidate else Plan('reference'))
        engine = Engine(model,p,fixture=fixture)
        traces = []
        output = []
        with engine.session():
            t = time.perf_counter()
            with engine.training() as w:
                with (streaming(engine,uncut=True) if trial else nullcontext()):
                    for row in rows:
                        guard()
                        trace = w.update(row,audit=True)
                        require(trace['frozen']==frozen,'frozen tensor mutation')
                        traces.append(trace)
            training = time.perf_counter()-t
            guard()
            model.eval()
            # Force dense native evaluation after the candidate update, never speculative or KV.
            from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy,numeric_answer
            from decimal import Decimal
            def collect(mod,args,out):
                output.append(tensors([('logits',out['logits'])]))
            t = time.perf_counter()
            with model.register_forward_hook(collect),torch.no_grad():
                answers = batch_greedy(model,tok,[x['prompt'] for x in tasks],
                                       max_new_tokens=max_new_tokens,batch_size=batch_size,
                                       progress_check=guard)
            bits = [numeric_answer(out['generated_text'])==Decimal(task['expected'])
                    for out,task in zip(answers,tasks,strict=True)]
            evaluation = time.perf_counter()-t
            require(output and tensors(model.named_buffers())==frozen and
                    tensors(model.named_parameters())==traces[-1]['weights'],'evaluation mutation')
        metrics = dict(load_verify_s=creation,audited_train_s=training,evaluation_s=evaluation,
                       forwards=len(output),tokens=sum(len(x['generated_ids']) for x in answers),
                       cached_bytes=engine.info['weights']['cached_bytes'])
        return parent,traces,digest(output),digest(answers),digest(bits),digest(_rng()),metrics

    try:
        control = run(False)
        gc.collect()
        other = run(True)
        require(control[0]==other[0],'different starting parent')
        mismatch = [(i+1,k) for i,(a,b) in enumerate(zip(control[1],other[1],strict=True))
                    for k in a if a[k]!=b[k]]
        fields = ('logits','generated','grades','rng')
        comparisons = dict(zip(fields,[a==b for a,b in zip(control[2:6],other[2:6])]))
        active = study=='stream' or other[-1]['cached_bytes']>0
        return dict(study=study,matched=active and not mismatch and all(comparisons.values()),
                    active=active,comparisons=comparisons,step_mismatches=mismatch,
                    updates_per_arm=len(rows),cases=len(tasks),native=control[-1],candidate=other[-1],
                    promotion_allowed=False,fixture=fixture)
    finally:
        _restore_rng(original)
