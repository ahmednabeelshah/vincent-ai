"""Bounded calibration on disposable training-only inputs, before a production session."""
from dataclasses import asdict
import math
from statistics import median
import time

from experiments.v9b_engine.resources import require, MIB
from experiments.v9b_engine.workload import digest
from experiments.v9b_round6.lineage import _rng, _restore_rng
from .engine import Plan, Engine, compatible, _available


def fingerprint(workload, source, fixture):
    h = compatible()
    h.pop('available_bytes')
    require(len(source)==40 and all(c in '0123456789abcdef' for c in source)
            and len(workload)==64 and all(c in '0123456789abcdef' for c in workload),
            'reviewed revision and workload digest required')
    return digest([source,workload,fixture,h])


def choose(records, horizon):
    require(type(horizon) is int and 1 <= horizon <= 10**6,'horizon')
    def score(row):
        return row['cold']+(horizon-1)*median(row['warm'])
    require(records and records[0]['plan']==asdict(Plan('reference')) and records[0]['proof'],
            'native measurement missing')
    eligible = [r for r in records if r.get('proof')==records[0]['proof']
                and r.get('active') is True and len(r['warm'])>=2
                and all(0 < x < math.inf for x in [r['cold'],*r['warm']])
                and Plan(**r['plan']).mode!='experimental']
    require(records[0] in eligible,'invalid baseline')
    best = min(eligible,key=score)
    return best if score(best)<.97*score(records[0]) else records[0]


def autotune(factory, workload, source, *, horizon, cache, fixture=False, scratch=None,
             candidates=None, reserve=3072*MIB, guard=lambda:None):
    """Factory must return a new student and exactly three matched, disposable rows.
    The caller owns an integrity-protected private cache. No silent reduction changes.
    """
    key = fingerprint(workload,source,fixture)
    choices = candidates if candidates is not None else [
        Plan(cache_bytes=2048*MIB),Plan(cache_bytes=512*MIB),Plan(kernel='numba',min_elements=1024**2)]
    require(1 <= len(choices) <= 6 and all(p.mode=='exact' for p in choices),'search bound')
    key = digest([key,horizon,[asdict(p) for p in choices],reserve])
    room = max(0,_available(compatible())-reserve)
    def resolve(records):
        winner = choose(records,horizon)
        plan = Plan(**winner['plan'])
        if plan.mode == 'reference' or plan.cache_bytes > room:
            return Plan()
        require(plan in choices,'unrecognized profile')
        return plan
    if key in cache:
        row = cache[key]
        if row.get('checksum') == digest([key,row.get('records')]):
            return resolve(row['records']),dict(hit=True,key=key,records=row['records'])
    def measure(plan):
        guard()
        model,rows = factory()
        require(len(rows)==3 and all(r.split=='train' for r in rows),'three train rows')
        engine = Engine(model,plan,fixture=fixture,reserve=reserve)
        start = time.perf_counter()
        traces,samples = [],[]
        with engine.session(), engine.training(scratch=scratch) as w:
            for row in rows:
                guard()
                t = time.perf_counter()
                traces.append(w.update(row,audit=True))
                samples.append(time.perf_counter()-t)
        elapsed = time.perf_counter()-start
        stats = engine.info['weights']
        active = (not stats['fallback'] and (plan.kernel=='torch' or stats['verified']>0)
                  and (not plan.cache_bytes or stats['hits']>0))
        return dict(plan=asdict(plan),proof=digest(traces),active=active,
                    cold=elapsed-sum(samples[1:]),warm=samples[1:],wall=elapsed)
    original = _rng()
    records = []
    try:
        for plan in [Plan('reference'),*choices]:
            if plan.cache_bytes > room:
                continue
            _restore_rng(original)
            records.append(measure(plan))
    finally:
        _restore_rng(original)
    result = resolve(records)
    cache[key] = dict(records=records,checksum=digest([key,records]))
    return result,dict(hit=False,key=key,records=records)


def tuned_engine(model, *, config, fixture=False):
    plan, evidence = autotune(**config,fixture=fixture)
    engine = Engine(model,plan,fixture=fixture,reserve=config.get('reserve',3072*MIB))
    engine.info['tuning'] = dict(profile=evidence['key'],hit=evidence['hit'])
    return engine


def evaluation_plan(model,tok,calibration,*,source,cache,fixture=False,
                    guard=lambda:None,batch_size=3,max_new_tokens=64,horizon=1,
                    candidates=None):
    """Training-only timing panel. Never use evaluation labels or a sealed split for tuning."""
    from experiments.v9b_engine.workload import tensors
    from experiments.v9b_round5.scope import require_fixture_scope
    require_fixture_scope(fixture)
    require(1 <= len(calibration) <= 12 and all(r['split']=='train' for r in calibration),
            'training-only bounded prompts')
    prompts = [r['prompt'] for r in calibration]
    plans = candidates if candidates is not None else [
        Plan(wave=batch_size),Plan(wave=12),Plan(wave=12,cache_bytes=2048*MIB)]
    require(0<len(plans)<=5 and all(p.mode=='exact' and p.storage=='ram' for p in plans),
            'evaluation search space')
    workload = digest(['evaluation',tensors(model.state_dict().items()),tok.sha256(),
                       batch_size,max_new_tokens,prompts,[asdict(p) for p in plans],horizon])
    key = fingerprint(workload,source,fixture)
    def select(records):
        winner = choose(records,horizon)
        plan = Plan(**winner['plan'])
        require(plan in plans or plan==Plan('reference'),'unrecognized evaluation profile')
        if plan.cache_bytes and plan.cache_bytes+3072*MIB>_available(compatible()):
            return Plan('reference')
        return plan
    if key in cache and cache[key].get('checksum')==digest([key,cache[key].get('records')]):
        return select(cache[key]['records']),dict(hit=True,key=key)
    original = _rng()
    training = [(m,m.training) for m in model.modules()]
    records = []
    native = None
    try:
        for p in [Plan('reference'),*plans]:
            guard()
            if p.cache_bytes and p.cache_bytes+3072*MIB>_available(compatible()):
                continue
            _restore_rng(original)
            engine = Engine(model,p,fixture=fixture)
            samples,proof = [],[]
            start = time.perf_counter()
            with engine.session():
                for _ in range(3):
                    guard()
                    t = time.perf_counter()
                    out,cert = engine.generate(tok,prompts,certificate=native,guard=guard,
                                             batch_size=batch_size,max_new_tokens=max_new_tokens)
                    samples.append(time.perf_counter()-t)
                    proof.append(digest(out))
                    if native is None:
                        native = cert
            enabled = (p.mode=='reference' or all(g['path']=='incremental' and g.get('verified')
                       for g in engine.info['generations']))
            elapsed = time.perf_counter()-start
            records.append(dict(plan=asdict(p),proof=digest(proof),active=enabled,
                                cold=elapsed-sum(samples[1:]),warm=samples[1:],wall=elapsed))
    finally:
        _restore_rng(original)
        for m,mode in training:
            m.training = mode
    result = select(records)
    cache[key] = dict(records=records,checksum=digest([key,records]))
    return result,dict(hit=False,key=key,records=records)
