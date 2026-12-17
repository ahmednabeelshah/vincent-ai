"""Public synthetic compositional learning: matched intervention, no private data."""
import argparse
import hashlib
import json
import math
import random
import statistics
import time

N, OPS = 7, 5
SEEDS = (11, 23, 37, 49, 61, 83)
BUDGETS = (32, 128, 512)
ARMS = ("terminal", "verified_trace", "corrupt_trace")
LR, AUX = 0.35, 0.5


def transition(op, x):
    return ((x+1), 2*x, (x+3), -x, (3*x+1))[op] % N


def examples(split):
    offsets = {"train": (0, 1, 2), "heldout": (3, 4)}[split]
    return [(a, (a+d)%OPS, x, transition(a,x),
             transition((a+d)%OPS, transition(a,x)))
            for a in range(OPS) for d in offsets for x in range(N)]


def softmax(row):
    mx = max(row)
    exp = [math.exp(z-mx) for z in row]
    total = sum(exp)
    return [z/total for z in exp]


def initial(seed):
    rng = random.Random(seed)
    return [[[rng.uniform(-.08,.08) for _ in range(N)]
             for _ in range(N)] for _ in range(OPS)]


def forward(w, a, b, x):
    p = softmax(w[a][x])
    rows = [softmax(row) for row in w[b]]
    q = [sum(p[k]*rows[k][j] for k in range(N)) for j in range(N)]
    return p, rows, q


def objective(w, item, arm):
    a,b,x,m,y = item
    p, rows, q = forward(w,a,b,x)
    loss = -math.log(q[y])
    if arm != "terminal":
        target = m if arm == "verified_trace" else transition(a,(x+1)%N)
        loss -= AUX*math.log(p[target])
    return loss


def gradient(w, item, arm):
    a,b,x,m,y = item
    p, rows, q = forward(w,a,b,x)
    g = [[[0.0]*N for _ in range(N)] for _ in range(OPS)]
    for k in range(N):
        posterior = p[k]*rows[k][y]/q[y]
        g[a][x][k] += p[k]-posterior
        for j in range(N):
            g[b][k][j] += posterior*(rows[k][j]-(j==y))
    if arm != "terminal":
        target = m if arm == "verified_trace" else transition(a,(x+1)%N)
        for j in range(N):
            g[a][x][j] += AUX*(p[j]-(j==target))
    return g


def argmax(p):
    return max(range(len(p)),key=p.__getitem__)


def evaluate(w, data):
    terminal = trace = rollout = 0
    losses = []
    for a,b,x,m,y in data:
        p,rows,q = forward(w,a,b,x)
        predicted_m = argmax(p)
        terminal += argmax(q)==y
        trace += predicted_m==m
        rollout += argmax(rows[predicted_m])==y
        losses.append(-math.log(q[y]))
    return {"n":len(data),"terminal_correct":terminal,"trace_correct":trace,
            "rollout_correct":rollout,"terminal_nll":statistics.mean(losses)}


def schedule(seed, data):
    rng = random.Random(seed ^ 0x139f)
    out = []
    while len(out)<max(BUDGETS):
        epoch = list(data)
        rng.shuffle(epoch)
        out.extend(epoch)
    return out[:max(BUDGETS)]


def run(seed):
    train, test = examples("train"), examples("heldout")
    stream = schedule(seed,train)
    result = {"seed":seed,"schedule_sha256":hashlib.sha256(json.dumps(stream).encode()).hexdigest(),"arms":{}}
    for arm in ARMS:
        w = initial(seed)
        snapshots = {"0":{"train":evaluate(w,train),"heldout":evaluate(w,test)}}
        for i,item in enumerate(stream,1):
            g = gradient(w,item,arm)
            for a in range(OPS):
                for x in range(N):
                    for j in range(N):
                        w[a][x][j] -= LR*g[a][x][j]
            if i in BUDGETS:
                snapshots[str(i)]={"train":evaluate(w,train),"heldout":evaluate(w,test)}
        result["arms"][arm]=snapshots
    return result


def contracts():
    train,test = examples("train"),examples("heldout")
    assert len(train)==105 and len(test)==70
    assert not ({(a,b) for a,b,*_ in train}&{(a,b) for a,b,*_ in test})
    assert {(a,x) for a,b,x,m,y in train}=={(a,x) for a,b,x,m,y in test}
    assert all(transition(a,(x+1)%N)!=m for a,b,x,m,y in train)
    assert all(y==transition(b,m) for a,b,x,m,y in train+test)
    w=initial(7)
    # Check all coordinates, including the shared-row case a == b.
    for item in (train[0],train[7]):
        for arm in ARMS:
            g=gradient(w,item,arm)
            for a in range(OPS):
                for x in range(N):
                    for j in range(N):
                        v=w[a][x][j]; eps=1e-5
                        w[a][x][j]=v+eps; plus=objective(w,item,arm)
                        w[a][x][j]=v-eps; minus=objective(w,item,arm)
                        w[a][x][j]=v
                        assert abs((plus-minus)/(2*eps)-g[a][x][j])<1e-7
    assert schedule(11,train)==schedule(11,train)
    assert len(schedule(11,train))==512
    print("COMPOSITION_CONTRACTS_PASS",flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--contracts",action="store_true")
    args=parser.parse_args()
    if args.contracts:
        contracts()
        return
    t=time.monotonic()
    rows=[run(s) for s in SEEDS]
    summary={}
    for budget in BUDGETS:
        key=str(budget)
        summary[key]={}
        for arm in ARMS:
            summary[key][arm]={metric:statistics.mean(r["arms"][arm][key]["heldout"][metric] for r in rows)
                for metric in ("terminal_correct","trace_correct","rollout_correct","terminal_nll")}
        diffs=[r["arms"]["verified_trace"][key]["heldout"]["terminal_correct"]-
               r["arms"]["terminal"][key]["heldout"]["terminal_correct"] for r in rows]
        summary[key]["paired_verified_minus_terminal"]=diffs
    # Fixed final-step gate: effect >= 7/70 and positive on >=5/6 seeds against both controls.
    final=str(BUDGETS[-1])
    differences={control:[r["arms"]["verified_trace"][final]["heldout"]["terminal_correct"]-
                            r["arms"][control][final]["heldout"]["terminal_correct"] for r in rows]
                 for control in ("terminal","corrupt_trace")}
    gate=all(statistics.mean(d)>=7 and sum(x>0 for x in d)>=5 for d in differences.values())
    print("COMPOSITION_RECEIPT "+json.dumps({"schema":1,"fixture":"mod7_affine_ordered_pair_disjoint_v1",
        "fixture_sha256":hashlib.sha256(json.dumps([examples("train"),examples("heldout")]).encode()).hexdigest(),
        "parameters":OPS*N*N,"lr":LR,"aux":AUX,"seeds":SEEDS,"budgets":BUDGETS,
        "train":105,"heldout":70,"summary":summary,"seed_results":rows,
        "fixed_gate":gate,"gate_differences":differences,"seconds":time.monotonic()-t,
        "scope":"synthetic structured transition learner; not V9B or natural language intelligence"},sort_keys=True),flush=True)


if __name__=="__main__":
    main()
