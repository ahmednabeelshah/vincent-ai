"""Public synthetic CPU screening kernels; no model, API, filesystem or code input."""
from __future__ import annotations

import math
import random
import time

VERSION = "public-micro-v1"
KERNELS = {"affine_fold": (4, 8, 16, 32), "int8_projection": (4, 8, 16, 32),
           "gradient_accumulation": (4, 8, 16, 32),
           "reasoning_dp": (4, 8, 16, 32), "continual_replay": (4, 8, 16, 32)}


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def execute(kind: str, width: int, seed: int) -> dict:
    """One seed, one actual matched computation; deterministic independent oracle."""
    if kind not in KERNELS or width not in KERNELS[kind] or type(seed) is not int:
        raise ValueError("Unregistered experiment")
    rng = random.Random(seed)
    t0 = time.perf_counter_ns()
    if kind == "affine_fold":
        # Exact integer arithmetic on independent generated matrices, not a timing claim.
        a = [[rng.randint(-8, 8) for _ in range(width)] for _ in range(4)]
        b = [[rng.randint(-8, 8) for _ in range(4)] for _ in range(3)]
        xs = [[rng.randint(-8, 8) for _ in range(width)] for _ in range(8)]
        control = [[_dot(row, [_dot(r, x) for r in a]) for row in b] for x in xs]
        folded = [[sum(b[i][j] * a[j][k] for j in range(4)) for k in range(width)] for i in range(3)]
        candidate = [[_dot(row, x) for row in folded] for x in xs]
        # Independent triple-loop reference, no candidate-built intermediates.
        reference = [[sum(b[i][j]*a[j][k]*x[k] for k in range(width) for j in range(4))
                      for i in range(3)] for x in xs]
        error = max(abs(x-y) for a0,b0 in zip(candidate,reference) for x,y in zip(a0,b0))
        passed = control == reference and candidate == reference
        metrics = {"max_abs_error": error, "control_outputs": 24, "candidate_outputs": 24}
    elif kind == "int8_projection":
        w = [rng.uniform(-2,2) for _ in range(width)]
        xs = [[rng.uniform(-1,1) for _ in range(width)] for _ in range(12)]
        scale = max(abs(x) for x in w)/127
        q = [max(-127,min(127,round(v/scale))) for v in w]
        control = [_dot(w,x) for x in xs]
        candidate = [_dot(q,x)*scale for x in xs]
        ref = [math.fsum(w[j]*x[j] for j in range(width)) for x in xs]
        ref_q = [math.fsum((q[j]*scale)*x[j] for j in range(width)) for x in xs]
        error = max(abs(c-r) for c,r in zip(candidate,ref))
        bound = max(scale/2*math.fsum(abs(v) for v in x) for x in xs)
        independent_error = max(abs(c-r) for c,r in zip(candidate,ref_q))
        passed = error <= bound+1e-10 and independent_error <= 1e-10 and max(abs(c-r) for c,r in zip(control,ref)) <= 1e-10
        metrics = {"max_abs_error": error, "preregistered_absolute_bound": bound,
                   "independent_error": independent_error, "control_outputs": 12, "candidate_outputs": 12}
    elif kind == "gradient_accumulation":
        # Actual tiny synthetic linear SGD, matched full-batch vs split accumulation.
        truth = [rng.uniform(-.5,.5) for _ in range(width)]
        train = [[rng.uniform(-1,1) for _ in range(width)] for _ in range(8)]
        held = [[rng.uniform(-1,1) for _ in range(width)] for _ in range(8)]
        labels = [_dot(truth,x) for x in train]
        test = [_dot(truth,x) for x in held]
        control = [0.0]*width
        candidate = [0.0]*width
        def loss(w):
            return math.fsum((_dot(w,x)-y)**2 for x,y in zip(held,test))/len(held)
        before = loss(control)
        for _ in range(8):
            # Independent coordinate-form gradient (full batch).
            grad = [math.fsum((_dot(control,x)-y)*x[j] for x,y in zip(train,labels))/8
                    for j in range(width)]
            control = [w-.04*g for w,g in zip(control,grad)]
            accum = [0.0]*width
            for start in (0,4):
                for x,y in zip(train[start:start+4],labels[start:start+4]):
                    residual = _dot(candidate,x)-y
                    for j in range(width):
                        accum[j] += residual*x[j]/8
            candidate = [w-.04*g for w,g in zip(candidate,accum)]
        c0,c1=loss(control),loss(candidate)
        error=max(abs(c-r) for c,r in zip(control,candidate))
        passed=error<=1e-10 and abs(c0-c1)<=1e-10 and all(math.isfinite(x) for x in (before,c0,c1))
        metrics={"initial_heldout_mse":before,"control_heldout_mse":c0,
                 "candidate_heldout_mse":c1,"max_update_error":error,"train_steps":8}
    elif kind == "reasoning_dp":
        # Count paths in a generated directed acyclic graph. Control uses
        # backwards memoized recursion; candidate uses forward topological DP.
        from functools import lru_cache
        edges=[tuple(j for j in range(i+1,min(width,i+5)) if rng.random()<.65)
               for i in range(width)]
        @lru_cache(None)
        def reference(i):
            return 1 if i==width-1 else sum(reference(j) for j in edges[i])
        control=reference(0)
        ways=[0]*width; ways[0]=1
        for i in range(width):
            for j in edges[i]: ways[j]+=ways[i]
        candidate=ways[-1]
        # Distinct reverse iterative recurrence as a second check.
        check=[0]*width; check[-1]=1
        for i in range(width-2,-1,-1): check[i]=sum(check[j] for j in edges[i])
        passed=control==candidate==check[0]
        metrics={"control_paths":control,"candidate_paths":candidate,"oracle_paths":check[0],
                 "edges":sum(map(len,edges))}
    else:
        # Sequential synthetic two-task learning, matched update/sample budget.
        # Holdout generation is disjoint from training. PASS requires neither
        # retention nor new-task loss to worsen relative to the control.
        truth_a=[rng.uniform(-.5,.5) for _ in range(width)]
        truth_b=[.8*v+rng.uniform(-.3,.3) for v in truth_a]
        def panel(truth):
            xs=[[rng.uniform(-1,1) for _ in range(width)] for _ in range(8)]
            return [(x,_dot(truth,x)) for x in xs]
        a,b,ha,hb=panel(truth_a),panel(truth_b),panel(truth_a),panel(truth_b)
        def train(w,mix):
            for x,y in mix:
                error=_dot(w,x)-y
                w=[v-.02*error*x[j] for j,v in enumerate(w)]
            return w
        initial=train([0.0]*width,a*4)
        control=train(initial[:],b*4)
        candidate=train(initial[:],(b[:4]+a[:4]+b[4:]+a[4:])*2)
        def oracle_loss(w,data):
            return math.fsum((math.fsum(w[j]*x[j] for j in range(width))-y)**2 for x,y in data)/len(data)
        old_a,old_b=oracle_loss(initial,ha),oracle_loss(initial,hb)
        ca,cb,pa,pb=oracle_loss(control,ha),oracle_loss(control,hb),oracle_loss(candidate,ha),oracle_loss(candidate,hb)
        passed=all(math.isfinite(x) for x in (ca,cb,pa,pb)) and pa<=ca+1e-10 and pb<=cb+1e-10
        metrics={"initial_retention_mse":old_a,"initial_new_mse":old_b,
                 "control_retention_mse":ca,"control_new_mse":cb,
                 "candidate_retention_mse":pa,"candidate_new_mse":pb,
                 "matched_updates":32}
    return {"verdict":"PASS_SCREEN" if passed else "REJECT_SCREEN",
            "metrics":metrics,"wall_ns":time.perf_counter_ns()-t0,
            "actual_model":False,"promotion_allowed":False}
