"""New depth-transfer benchmark with stronger primitive-supervised baselines."""
import hashlib
import itertools
import json
import math
import random
import statistics
import time
from experiments.vincent_unified.learning_acquisition import composition as c

SEEDS=(101,113,127,139,151,163)
ARMS=("terminal","joint","primitive_only","staged")
BUDGET=512
WARM=128
INIT_SCALE=.7
TABLE_SEED=247
PANEL_SEED=991


def fixture():
    rng=random.Random(TABLE_SEED)
    tables=[]
    for _ in range(c.OPS):
        table=list(range(c.N));rng.shuffle(table);tables.append(table)
    train=[(a,(a+d)%c.OPS,x,tables[a][x],tables[(a+d)%c.OPS][tables[a][x]])
           for a in range(c.OPS) for d in (0,1,2) for x in range(c.N)]
    rng=random.Random(PANEL_SEED)
    panels={}
    for depth in (3,4,5):
        # Every evaluation path contains at least one ordered pair withheld from training.
        pool=[seq for seq in itertools.product(range(c.OPS),repeat=depth)
              if any((b-a)%c.OPS in (3,4) for a,b in zip(seq,seq[1:]))]
        chosen=rng.sample(pool,60)
        panels[depth]=[]
        for seq in chosen:
            for x in range(c.N):
                y=x
                for a in seq:y=tables[a][y]
                panels[depth].append((seq,x,y))
    return tables,train,panels


def init(seed):
    rng=random.Random(seed)
    return [[[rng.uniform(-INIT_SCALE,INIT_SCALE) for _ in range(c.N)]
              for _ in range(c.N)] for _ in range(c.OPS)]


def primitive_gradient(w,item):
    a,b,x,m,y=item
    g=[[[0.0]*c.N for _ in range(c.N)] for _ in range(c.OPS)]
    p=c.softmax(w[a][x])
    for j in range(c.N):g[a][x][j]=p[j]-(j==m)
    return g


def evaluate(w,panel):
    matrices=[[c.softmax(row) for row in op] for op in w]
    exact=rollout=0
    nll=0.0
    for seq,x,y in panel:
        p=[float(k==x) for k in range(c.N)]
        hard=x
        for a in seq:
            p=[sum(p[k]*matrices[a][k][j] for k in range(c.N)) for j in range(c.N)]
            hard=c.argmax(matrices[a][hard])
        exact+=c.argmax(p)==y
        rollout+=hard==y
        nll-=math.log(p[y])
    return {"n":len(panel),"exact":exact,"rollout":rollout,"nll":nll/len(panel)}


def run(seed,train,panels):
    stream=c.schedule(seed,train)
    arms={}
    for arm in ARMS:
        w=init(seed)
        initial={str(k):evaluate(w,v) for k,v in panels.items()}
        for i,item in enumerate(stream,1):
            if arm=="primitive_only" or (arm=="staged" and i<=WARM):
                g=primitive_gradient(w,item)
            else:
                g=c.gradient(w,item,"verified_trace" if arm=="joint" else "terminal")
            for a in range(c.OPS):
                for x in range(c.N):
                    for j in range(c.N):w[a][x][j]-=c.LR*g[a][x][j]
        arms[arm]={"initial":initial,"final":{str(k):evaluate(w,v) for k,v in panels.items()}}
    return {"seed":seed,"schedule_sha256":hashlib.sha256(json.dumps(stream).encode()).hexdigest(),"arms":arms}


def main():
    start=time.monotonic()
    tables,train,panels=fixture()
    assert all(sorted(t)==list(range(c.N)) for t in tables)
    assert len({tuple(t) for t in tables})==c.OPS
    assert len(train)==105
    assert all(len(v)==420 and len({(s,x) for s,x,y in v})==420 for v in panels.values())
    assert all(any((b-a)%c.OPS in (3,4) for a,b in zip(seq,seq[1:]))
               for panel in panels.values() for seq,x,y in panel)
    w=init(3);item=train[0]
    a,b,x,m,y=item
    g=primitive_gradient(w,item)
    for j in range(c.N):
        orig=w[a][x][j];eps=1e-5
        w[a][x][j]=orig+eps;plus=-math.log(c.softmax(w[a][x])[m])
        w[a][x][j]=orig-eps;minus=-math.log(c.softmax(w[a][x])[m])
        w[a][x][j]=orig
        assert abs((plus-minus)/(2*eps)-g[a][x][j])<1e-7
    rows=[run(s,train,panels) for s in SEEDS]
    summary={str(depth):{arm:{metric:statistics.mean(row["arms"][arm]["final"][str(depth)][metric] for row in rows)
                              for metric in ("exact","rollout","nll")} for arm in ARMS}
             for depth in panels}
    # Improvement over the stronger baseline is NOT assumed; require >=21/420
    # exact depth-5 gain on >=5 seeds against BOTH primitive and staged controls.
    differences={arm:[row["arms"]["joint"]["final"]["5"]["exact"]-row["arms"][arm]["final"]["5"]["exact"]
                      for row in rows] for arm in ("primitive_only","staged")}
    gate=all(sum(d>=21 for d in vals)>=5 for vals in differences.values())
    labels={"terminal":{"terminal":512,"primitive":0},"joint":{"terminal":512,"primitive":512},
            "primitive_only":{"terminal":0,"primitive":512},"staged":{"terminal":384,"primitive":128}}
    print("DEPTH_RECEIPT "+json.dumps({"schema":1,"fixture":"hidden_permutation_unseen_depth_v1",
          "fixture_sha256":hashlib.sha256(json.dumps([tables,train,panels],sort_keys=True).encode()).hexdigest(),
          "seeds":SEEDS,"budget":BUDGET,"warm":WARM,"init_scale":INIT_SCALE,"labels_per_arm":labels,
          "train_n":105,"heldout_per_depth":420,"summary":summary,"seed_results":rows,
          "joint_superiority_gate":gate,"depth5_paired_differences":differences,
          "seconds":time.monotonic()-start,"scope":"synthetic depth generalization only"},sort_keys=True),flush=True)


if __name__=="__main__":main()
