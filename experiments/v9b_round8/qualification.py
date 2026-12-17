"""Disposable parity, restore, and performance diagnostics. Return aggregates only."""
from contextlib import nullcontext
from dataclasses import asdict
import gc
import random
from time import perf_counter as clock

import numpy as np
import torch

from experiments.v9b_engine.resources import MIB,require
from experiments.v9b_engine.workload import digest,tensors
from experiments.v9b_round5.scope import require_fixture_scope
from experiments.v9b_round6.lineage import _rng,_restore_rng
from .boundary import cases
from .capacity import plan,limits
from .engine import Engine,Plan
from .native import Native
from .rehearsal import isolated
from .stream import streaming


def qualify(factory,protocol,guard,report,*,fixture=False):
    require_fixture_scope(fixture)
    original = _rng()
    try:
        with isolated(fixture=fixture) as space:
            _trial(factory,protocol,guard,report,space,fixture)
        report.update(scratch_removed=True,matched=True)
    finally:
        _restore_rng(original)


def _trial(factory,protocol,guard,report,space,fixture):
    scratch,store,open_log = space
    fingerprint = []
    threads = torch.get_num_threads()
    report.update(matched=False,remote_transfer=False,publication=False,steps_completed=0,
                  fixture=fixture,threads=threads,load_s=[],input_checks_s=[])
    def fresh():
        guard()
        gc.collect()
        require(limits()['cores']>=threads,'thread capacity')
        t = clock()
        m,tok = factory()
        report['load_s'].append(clock()-t)
        t = clock()
        rows,tasks = cases(tok)
        parent = digest([tensors(m.state_dict().items()),tok.sha256(),m.config])
        bind = digest([protocol,parent,[asdict(r) for r in rows],tasks,13,'control',1e-5,threads])
        if not fingerprint:
            fingerprint.append(bind)
        require(fingerprint==[bind],'original drift')
        report['input_checks_s'].append(clock()-t)
        random.seed(13)
        np.random.seed(13)
        torch.manual_seed(13)
        return m,tok,rows,tasks,bind

    def panel(m,tok,tasks,mode):
        guard()
        cap = plan(m,ceiling=2048*MIB if mode=='exact' else 0,
                   reserve=3072*MIB,expected_threads=threads)
        trace = []
        first_forward = []
        def capture(module,args,out):
            if not first_forward:
                first_forward.append(clock()-t)
            trace.append(tensors([('logits',out['logits'])]))
        engine = Engine(m,Plan(mode,cache_bytes=cap['cache_bytes']),fixture=fixture)
        t = clock()
        with engine.session(),m.register_forward_hook(capture):
            score = engine.evaluate(tok,tasks,batch_size=3,max_new_tokens=64,guard=guard)
        elapsed = clock()-t
        info = engine.info
        n = sum(len(o['generated_ids']) for o in score['outputs'])
        require(trace and n and info['generations'][0]['path']=='reference','native first pass')
        stats = info['weights']
        report['panel_'+mode] = dict(seconds=elapsed,forwards=len(trace),tokens=n,tokens_s=n/elapsed,
            first_forward_s=first_forward[0],
            cached_bytes=stats['cached_bytes'],hits=stats['hits'],admitted=cap['cache_bytes'])
        return digest([trace,score['outputs'],score['bits'],_rng()])

    def first_pass():
        m,tok,_,tasks,_ = fresh()
        m.eval().requires_grad_(False)
        before = tensors(m.state_dict().items())
        oracle = panel(m,tok,tasks,'reference')
        require(before==tensors(m.state_dict().items()),'reference mutation')
        trial = panel(m,tok,tasks,'exact')
        require(before==tensors(m.state_dict().items()),'evaluation mutation')
        report['first_pass_match'] = trial==oracle
        report['cache_active'] = report['panel_exact']['hits']>0
        require(trial==oracle,'panel drift')

    def trajectory(arm,oracle=None,resume=None):
        report['stage'] = arm
        m,tok,rows,tasks,bind = fresh()
        frozen = tensors(m.named_buffers())
        native = arm=='native'
        durable = arm in ('stream','resume')
        cfg = Plan('reference') if native else Plan('experimental',storage='paged' if durable else 'ram')
        e = Engine(m,cfg,fixture=fixture)
        proof = []
        locator = None
        start = clock()
        with (nullcontext() if not durable else open_log(bind,resume)) as log,e.session():
            journal = None if not durable else Native(log,protocol=protocol,fixture=fixture)
            with e.training(journal=journal,expected=resume[1] if resume else bind,scratch=scratch) as w:
                require(w.step==(2 if resume else 0),'resume cursor')
                if resume:
                    def restored():
                        for name in w.params:
                            a,b = w.opt.read(name)
                            require(w.opt.count[name]==2,'clock drift')
                            yield 'mean.'+name,a
                            yield 'variance.'+name,b
                    require(tensors(restored())==oracle[1]['moments'],'moment drift')
                    require(w.progress['order']==oracle[1]['order'] and digest(_rng())==oracle[1]['rng']
                            and tensors(m.named_parameters())==oracle[1]['weights'],'restore drift')
                with (nullcontext() if native else streaming(e,uncut=True)) as slab:
                    for i in range(w.step,3):
                        guard()
                        step = w.update(rows[i],audit=True)
                        report['steps_completed'] += 1
                        require(step['frozen']==frozen,'frozen drift')
                        if oracle is not None:
                            diff = [k for k in step if step[k]!=oracle[i][k]]
                            if diff:
                                report['mismatch_fields'] = diff
                                report['mismatch_step'] = i+1
                            require(not diff,'training drift')
                        proof.append(step)
                        if i==1 and durable:
                            guard()
                            head = w.save()
                            locator = log.published[-1]
                            require(locator[1]==head['sha256'],'head mismatch')
                require(slab is None or len(slab.checked)==len(slab.stamps),'inactive stream')
            report[arm] = dict(audited_s=clock()-start,
                compute_s=sum(sum(e.clock.events[k]) for k in ('forward','backward','clip','optimizer')),
                stages={key:sum(v) for key,v in e.clock.events.items()})
        return proof,locator

    report['stage'] = 'TRAIN'
    oracle,_ = trajectory('native')
    trajectory('stream_ram',oracle)
    _,locator = trajectory('stream',oracle)
    require(locator and store.written>0,'scratch snapshot missing')
    amount = store.written
    trajectory('resume',oracle,locator)
    require(store.written==amount,'duplicate publication')
    report.update(continuation_match=True,scratch_bytes=amount,duplicate_bytes=0)
    report['stage'] = 'PANEL'
    first_pass()
