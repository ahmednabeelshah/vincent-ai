"""Deterministic progressive train-only scheduling, not dataset admission.

A stage plan binds exact row IDs, schedule, seed and trace policy. The executor
must independently verify tokenization, actual trace provenance and plan digest.
"""
from collections import defaultdict
from random import Random
from .curriculum import validate_records, stage
from experiments.v9b_engine.workload import digest


def stage_plan(rows, level, *, batch_size, updates, replay_per_batch, seed, trace):
    identity=validate_records(rows)
    selected=stage(rows,level,trace=trace)
    if (any(type(v) is not int for v in (batch_size,updates,replay_per_batch,seed))
        or not 1<=batch_size<=64 or not 1<=updates<=10000
        or not 0<=replay_per_batch<batch_size or type(trace) is not bool):
        raise ValueError("bounded plan")
    current=defaultdict(list); replay=defaultdict(list)
    for row in sorted(selected,key=lambda r:(r.family,r.problem_id)):
        (current if row.complexity==level else replay)[row.family].append(row.problem_id)
    if not current or (replay_per_batch and not replay):
        raise ValueError("missing current or replay rows")
    rng=Random(seed)
    def draw(pool,n):
        keys=list(sorted(pool))
        if not n:return []
        if not keys:raise ValueError("empty draw")
        rng.shuffle(keys)
        return [rng.choice(pool[keys[i%len(keys)]]) for i in range(n)]
    batches=[]
    for i in range(updates):
        b=draw(current,batch_size-replay_per_batch)+draw(replay,replay_per_batch)
        rng.shuffle(b)
        batches.append(b)
    result=dict(schema="progressive-schedule-v1", records=identity, level=level,
                batch_size=batch_size,updates=updates,replay_per_batch=replay_per_batch,
                seed=seed,trace=trace,batches=batches)
    return result,digest(result)
