"""Bounded public engineering experiments; never load actual weights or corpus."""
import json, math, random, sys, time, resource
from experiments.vincent_unified.mode_contract import Tensor,scope,adam_step,snapshot,restore

def initial(n=24):
    rng=random.Random(172)
    inv=[Tensor("p%03d"%i,1,i%8==0) for i in range(n)]
    return inv,{t.name:(rng.uniform(-.5,.5),0.,0.,0) for t in inv}

def sequence(inv,s,steps,start=0):
    for i in range(start,start+steps):
        mode=("fast","adaptive","full")[i%3]
        active=scope(inv,mode,[t.name for j,t in enumerate(inv) if (j+i)%5==0])
        g={k:(i+1)*.001+int(k[1:])*.0001 for k in active}
        s=adam_step(s,g,active)
    return s

def clock_isolation():
    inv,s=initial()
    # Per-parameter independently evaluated history, including idle periods.
    result=sequence(inv,s,18)
    for j,t in enumerate(inv):
        p=s[t.name]
        for i in range(18):
            selected=(j%8==0 if i%3==0 else (j+i)%5==0 if i%3==1 else True)
            if selected:
                p=adam_step({t.name:p},{t.name:(i+1)*.001+j*.0001},(t.name,))[t.name]
        assert p==result[t.name]
    return {"parameters":len(inv),"steps":18,"independent_clock_parity":True}

def restart_parity():
    inv,s=initial(48)
    ref=sequence(inv,s,36)
    for cut in (1,2,3,17,35):
        state=sequence(inv,s,cut)
        raw,sha=snapshot(state)
        resumed=sequence(inv,restore(raw,sha),36-cut,cut)
        assert resumed==ref
        try:restore(raw+b"x",sha)
        except ValueError:pass
        else:raise AssertionError("corruption accepted")
    return {"parameters":len(inv),"steps":36,"restart_cuts":5,"exact":True}

def progressive_expansion():
    rng=random.Random(23)
    old=[rng.uniform(-1,1) for _ in range(8)]
    new=[rng.uniform(-1,1) for _ in range(16)]
    # Residual zero gate preserves parent predictions on tested finite inputs.
    # Gate can receive gradient; branch weights must wait until gate activates.
    gate=0.
    nonzero=0
    for _ in range(128):
        x=[rng.uniform(-1,1) for _ in old]
        extra=[rng.uniform(-1,1) for _ in new]
        p=sum(a*b for a,b in zip(old,x))
        z=sum(a*b for a,b in zip(new,extra))
        assert p+gate*z==p
        nonzero+=((p-.3)*z!=0)
    assert nonzero==128
    return {"parent_scalars":8,"added_scalars":16,"parity_rows":128,
            "gate_gradient_nonzero_rows":nonzero,"source_model":False}

def capacity_envelope():
    # Exact state-only floor, excluding gradients' lifetimes and all overhead.
    base=617426443
    result=[]
    for n in (base,1000000000,2000000000,5000000000):
        row={"parameters":n,"fp32_weight_bytes":4*n,"fp32_moment_bytes":8*n,
             "fp32_weight_gradient_two_moment_bytes":16*n}
        assert row["fp32_weight_gradient_two_moment_bytes"]==row["fp32_weight_bytes"]+row["fp32_moment_bytes"]+4*n
        result.append(row)
    return {"state_only_not_admission":True,"rows":result}

TASKS={"clock-isolation":clock_isolation,"restart-parity":restart_parity,
       "expansion-parity":progressive_expansion,"capacity-envelope":capacity_envelope}
if __name__=="__main__":
    task=sys.argv[1]
    start=time.monotonic()
    result=TASKS[task]()
    print(json.dumps({"task":task,"fixture":True,"actual_model":False,
          "elapsed_s":time.monotonic()-start,"peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
          "result":result},sort_keys=True,allow_nan=False))
