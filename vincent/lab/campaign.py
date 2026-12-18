"""Train in one process and score frozen candidates in another. Public only."""
import json
from pathlib import Path
import random
import time
import os

from vincent.factory.contracts import require, stable_digest
from vincent.research_v2.search_gate import compare_panel, finalize_family
from . import discovery
from .discovery import fit, predict, EPS, OPS
from .engine import train, unpack, export, encode
from .tasks import build, DOMAINS, COLUMNS

SEEDS = (118033, 118043, 118051, 118057)
CONTROLS = ("linear","all_terms","random","greedy")
FAMILY = [(c,"adaptive") for c in CONTROLS]


def persist(path, value):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        f.write(encode(value))
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def random_path(t,d,seed,baseline):
    """Same acceptance test and cap, uniform sampling without neural proposals."""
    rng = random.Random(seed)
    state = dict(model=baseline,failed=[],trials=0)
    while state["trials"] < 8:
        old = state["model"]
        choices = [o for o in OPS if o not in old["families"] and o not in state["failed"]]
        if not choices or len(old["families"]) >= 3 or float(abs(predict(old,d[0])-d[1]).max()) <= EPS:
            break
        op = rng.choice(choices)
        new = fit(*t,old["families"]+[op])
        if discovery.compare(old,new,*d)["accepted"]:
            state.update(model=new,failed=[])
        else:
            state["failed"].append(op)
        state["trials"] += 1
    return state


def run(root):
    start = time.monotonic()
    root = Path(root)
    root.mkdir(parents=True,exist_ok=True)
    tasks = {n:(build(n,"train"),build(n,"dev")) for n in DOMAINS}
    runs = []
    for seed in SEEDS:
        path = root/f"journal-{seed}.sqlite"
        # Deliberate checkpoint/reopen after trading has begun.
        train(path,tasks,seed,limit=2)
        head,state = train(path,tasks,seed)
        require(state["frozen"],"campaign did not finish")
        require(train(path,tasks,seed) == (head,state),"non-idempotent restart")
        persist(root/f"research-memory-{seed}.json",export(state))
        models = {}
        for j,n in enumerate(DOMAINS):
            skill = state["skills"][n]
            t,d = map(unpack,tasks[n])
            ctrl = random_path(t,d,seed+j*100,skill["baseline"])
            fix = next(e for e in state["events"] if e["kind"]=="repair" and e["target"]==n)
            models[n] = dict(greedy=fix["old"],refits=len(fix["attempts"]),adaptive=skill["model"],linear=skill["baseline"],
                            random=ctrl["model"],all_terms=fit(*t,list(OPS)),
                            random_trials=ctrl["trials"],adaptive_trials=skill["trials"])
        events = [e for e in state["events"] if e["kind"]=="experiment"]
        runs.append(dict(seed=seed,models=models,head=head,manifest=state["manifest"],
                     accepted=sum(e["accepted"] for e in events),experiments=len(events),
                     neural_updates=sum(e["policy"]["training_steps"] for e in events)))
    frozen = dict(runs=runs, columns=COLUMNS, family=FAMILY,source=os.environ.get("GITHUB_SHA","offline"))
    persist(root/"frozen.json",frozen)
    print("FROZEN",encode(dict(digest=stable_digest(frozen),seconds=time.monotonic()-start,
          seeds=[{k:v for k,v in r.items() if k not in ("models","manifest")} for r in runs])),flush=True)


def verify(root):
    from experiments.v9b_engine.resources import memory
    root = Path(root)
    frozen = json.loads((root/"frozen.json").read_text())
    runs = frozen["runs"]
    require([r["seed"] for r in runs] == list(SEEDS) and
            frozen["family"] == [list(f) for f in FAMILY] and
            frozen["source"] == os.environ.get("GITHUB_SHA","offline"),"study mismatch")
    from .engine import Ledger
    for r in runs:
        ledger = Ledger(root/("journal-%s.sqlite"%r["seed"]))
        head,s = ledger.load()
        ledger.close()
        require(head == r["head"] and s["frozen"] and r["manifest"] == s["manifest"], "bad journal")
        for n in DOMAINS:
            model = r["models"][n]["adaptive"]
            terminal = next(e for e in s["events"] if e["kind"]=="freeze" and e["target"]==n)
            require(stable_digest(model)==terminal["model_digest"] and
                    s["skills"][n]["model"]==model,"earlier skill changed")
    panels, scores, outputs = [], {}, {}
    for n in DOMAINS:
        used = set()
        for split in ("train","dev","confirmation","ood","retention"):
            rows = build(n,split)
            ids = [stable_digest([n,row[0]]) for row in rows]
            require(len(set(ids))==len(ids) and not used.intersection(ids),"split overlap")
            used.update(ids)
            if split in ("train","dev"):
                continue
            x,y = unpack(rows)
            label = n+"/"+split
            grid = {}
            for arm in (*CONTROLS,"adaptive"):
                grid[arm] = [(abs(predict(r["models"][n][arm],x)-y)<=EPS).tolist() for r in runs]
            scores[label] = {a:[sum(row) for row in mat] for a,mat in grid.items()}
            panels.append(dict(label=label,**compare_panel(question_ids=ids,seeds=SEEDS,
                            outcomes=grid,family=FAMILY,resamples=2048)))
            outputs[label] = dict(ids=ids,correct=grid)
    tests = finalize_family(panels)
    primary = runs[0]  # Prespecified export, never selected using test results.
    bundle = dict(version=1,scope="public_synthetic_research_only",seed=SEEDS[0],
                  columns=COLUMNS, models={n:m["adaptive"] for n,m in primary["models"].items()})
    persist(root/"skills.json",bundle)
    persist(root/"outcomes.json",outputs)
    receipt = dict(frozen_digest=stable_digest(frozen),bundle_digest=stable_digest(bundle),
             scores=scores,questions_per_panel=96, tests=tests,resources=memory(),
             autonomous_trials=[sum(m["adaptive_trials"] for m in r["models"].values()) for r in runs],
             refits=[sum(m["refits"] for m in r["models"].values()) for r in runs],
             random_trials=[sum(m["random_trials"] for m in r["models"].values()) for r in runs],
             scientific_acceptance=False,private_updates=0,auto_promoted=False,
             scope="public, structured numeric inputs, synthetic, exploratory")
    persist(root/"evaluation.json",receipt)
    print("BUNDLE",encode(bundle),flush=True)
    print("LAB_RESULT",encode({**receipt,"tests":[[t["panel"],t["control"],t["mean_delta"],
        t["holm_p"],t["exploratory_superiority"]] for t in tests]}),flush=True)
