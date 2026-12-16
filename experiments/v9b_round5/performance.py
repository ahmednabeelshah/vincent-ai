"""Timing screens for this host and workload only. Reject numerical drift."""
from contextlib import ExitStack
from dataclasses import asdict
import gc
import math
from statistics import median
from time import perf_counter

import torch
from experiments.v9b_engine.resources import MIB, require, memory, room
from experiments.v9b_engine.train import Policy
from experiments.v9b_engine.workload import digest, tensors
from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy, weight_cache
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
from .diagnostics import prompts_for
from .hardware import session, admit
from .learning import ARMS, update


def choose(records, reference):
    """Never compare unlike reductions, generators, identities or failed times."""
    choices = [r for r in records if r.get('proof') == reference and reference
               and r.get('verified') and math.isfinite(r['seconds']) and r['seconds'] > 0]
    require(choices, 'no verified execution mode')
    return min(choices, key=lambda r:r['seconds'])


def decoder(name):
    if name == 'reference':
        return batch_greedy
    require(name in ('incremental','dynamic','cache'), 'unverified decoder name')

    def generate(model, tok, prompts, **options):
        # Width-aware waves cap activation growth. Preserve original reference
        # groups for the low-margin fallback. Sort/order handled by exact decoder.
        longest = max(len(tok.encode(t)) for t in prompts) + options['max_new_tokens'] + 4
        capacity = min(32, max(1, 1024 // longest))
        kwargs = dict(decode_rows=options['batch_size'] if name=='incremental' else capacity,
                      prefill_rows=min(8, capacity))
        with ExitStack() as stack:
            if name == 'cache':
                budget = max(0, min(512*MIB, (room()-256*MIB)//2))
                x = torch.tensor([tok.encode(tok.render_chat(
                    [dict(role='user',content=prompts[0])],add_generation_prompt=True))])
                info = stack.enter_context(weight_cache(model,max_bytes=budget,probe=x))
                if not info['enabled'] or info['exact_probe'] is not True:
                    return batch_greedy(model,tok,prompts,**options)
            return exact_batch_greedy(model,tok,prompts,**options,**kwargs)
    return generate


def measure(fn, repeats):
    values, times = [], []
    for _ in range(repeats+1):
        tic = perf_counter()
        value = fn()
        times.append(perf_counter()-tic)
        values.append(value)
    return values, times


def result(name, proof, times, setup, reference, horizon):
    # Selection uses measured median including first-use overhead amortized only
    # over the declared horizon. Report actual warm and total probes separately.
    return dict(name=name, proof=proof, verified=proof==reference, cold=times[0], setup=setup,
                warm=times[1:], median=median(times[1:]), measured=setup+sum(times),
                seconds=(setup+times[0]+(horizon-1)*median(times[1:]))/horizon,
                peak_rss=memory()['peak_rss'])


def calibrate(factory, threads, *, repeats=3, horizon=1000, arm='joint',
              optimizer='ram', budget=4, scratch=None, workstation=False,
              counts=(1,1), check=lambda:None):
    """Only disposable students. No production, acceptance or validation examples."""
    import tempfile
    require(1 <= repeats <= 20 and 1 <= horizon <= 10**9 and threads==torch.get_num_threads(),
            'calibration bounds')
    training, inference = [], []
    recipe = ARMS[arm]
    proof = None
    parent = None
    configurations = [('native',(0,1,2)),('native',())]
    if not workstation:
        configurations.extend([('workspace',()),('selective',()),('workspace',(0,1,2))])
    for backend,cuts in configurations:
        check()
        gc.collect()
        m,tok,data = factory()
        batch = data.sample(83,0,3,counts,{})
        fingerprint = digest([tensors(m.state_dict().items()),tok.sha256(),
                              [[list(r.ids) for r in side] for side in batch]])
        parent = parent or fingerprint
        require(parent==fingerprint, 'unmatched controls')
        policy = Policy(backend,cuts,optimizer,micro=1)
        name = 'round4' if backend=='native' and cuts else backend + ('_cut' if cuts else '')
        before = tensors(m.named_buffers())
        try:
            with tempfile.TemporaryDirectory(dir=scratch) as tmp:
                begin = perf_counter()
                with session(m,policy,tmp,workstation) as tr:
                    setup = perf_counter()-begin
                    admit(tr,max(len(r.ids) for side in (data.current,data.replay,data.dev,
                                                        data.retention) for r in side),tmp)
                    with torch.no_grad():
                        logits = m(torch.tensor([batch[0][0].ids]))['logits']
                    def timed_update():
                        check()
                        return update(tr,*batch,recipe,1e-5)
                    rows, times = measure(timed_update, repeats)
                    check()
                    audit = update(tr,*batch,recipe,1e-5,audit=True)
                    require(before==tensors(m.named_buffers()), 'changed banks')
                    signature = digest([parent,tensors([('logits',logits)]),rows,audit])
                    proof = proof or signature
                    training.append(dict(result(name,signature,times,setup,proof,horizon),
                                         policy=asdict(policy)))
        except (MemoryError, ValueError, RuntimeError) as exc:
            if proof is None:
                raise
            training.append(dict(name=name, verified=False, failure=type(exc).__name__))
        finally:
            del m, tok, data
            if 'tr' in locals():
                del tr
    check()
    m,tok,data = factory()
    m.eval()
    prompts = prompts_for(tok, data.current[:6])
    original = tensors(m.state_dict().items())
    expected = None
    for name in ('reference','incremental','dynamic','cache'):
        if workstation and name=='cache':
            continue
        generate = decoder(name)
        try:
            values,times = measure(lambda:generate(m,tok,prompts,max_new_tokens=budget,
                                        batch_size=3,progress_check=check),repeats)
            signature = digest([parent,prompts,values])
            expected = expected or signature
            inference.append(result(name,signature,times,0.,expected,horizon))
        except (MemoryError,ValueError,RuntimeError) as exc:
            if expected is None:
                raise
            inference.append(dict(name=name, verified=False, failure=type(exc).__name__))
    require(original==tensors(m.state_dict().items()), 'inference modified model')
    x = torch.tensor([data.current[0].ids])
    check()
    with torch.inference_mode():
        ref = m(x)['logits']
        try:
            with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
                z = m(x)['logits'].float()
            mixed = dict(bitwise=torch.equal(ref,z), max_abs=float((ref-z).abs().max()),
                         argmax_equal=torch.equal(ref.argmax(-1),z.argmax(-1)), enabled=False)
        except (ValueError,RuntimeError,TypeError) as exc:
            mixed = dict(failure=type(exc).__name__,enabled=False)
    return dict(threads=threads, simd=torch.backends.cpu.get_cpu_capability(),
                train=training, generate=inference, bf16=mixed,
                workload=dict(arm=arm, optimizer=optimizer, horizon=horizon, budget=budget,
                              repeats=repeats, parent=parent),
                selected=dict(train=choose(training,proof)['name'],
                              generate=choose(inference,expected)['name']))


def select(screens):
    """Compare isolated worker trials to a fixed, thread-pinned reference."""
    require(screens and all(s['workload']==screens[0]['workload'] for s in screens),
            'screen mismatch')
    picks = {}
    for key in ('train','generate'):
        rows = [dict(r,threads=s['threads']) for s in screens for r in s[key]]
        best = choose(rows,rows[0]['proof'])
        same = next(r for r in rows if r['threads']==best['threads'] and r['name']==rows[0]['name'])
        picks[key] = dict(name=best['name'],threads=best['threads'],proof=best['proof'],
                          warm_ratio=same['median']/best['median'],
                          measured_ratio=same['measured']/best['measured'])
        if key == 'train':
            picks[key]['policy'] = best['policy']
    return picks
