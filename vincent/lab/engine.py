"""Transactional cycle. A submitted run may resume only against its original manifest."""
import json
from pathlib import Path
import sqlite3

from vincent.factory.contracts import require, stable_digest
from vincent.scientist.contracts import ImmutableAcceptancePolicy
from vincent.vri.memory import ResearchMemory
from .discovery import EPS, matrix, fit, step, predict, repair

VERSION = "vincent-lab-1.1"


def encode(data):
    return json.dumps(data,sort_keys=True,separators=(",",":"),allow_nan=False)


class Ledger:
    """Exclusive single-step writes, immutable ancestry, idempotent resume."""
    def __init__(self, path):
        self.db = sqlite3.connect(path,timeout=30,isolation_level=None)
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("CREATE TABLE IF NOT EXISTS events (n INTEGER PRIMARY KEY, prev TEXT, body TEXT, digest TEXT UNIQUE)")

    def load(self):
        prev = ""
        last = None
        for i,(n,parent,body,digest) in enumerate(self.db.execute(
                "SELECT n,prev,body,digest FROM events ORDER BY n")):
            require(n == i and parent == prev and
                    stable_digest([n,parent,body]) == digest,"journal integrity violation")
            prev, last = digest, json.loads(body)
        return prev,last

    def transaction(self, fn):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            prev, old = self.load()
            obj = fn(old)
            if obj is not None:
                n = self.db.execute("SELECT count(*) FROM events").fetchone()[0]
                payload = encode(obj)
                digest = stable_digest([n,prev,payload])
                self.db.execute("INSERT INTO events VALUES (?,?,?,?)",(n,prev,payload,digest))
            self.db.execute("COMMIT")
            return obj
        except BaseException:
            self.db.execute("ROLLBACK")
            raise

    def close(self):
        self.db.close()


def unpack(rows):
    require(8 <= len(rows) <= 2048,"need 8..2048 examples")
    x = matrix([r[0] for r in rows])
    labels = [r[1] for r in rows]
    require(all(type(v) in (float,int) and abs(v) <= 1e15 for v in labels),"invalid labels")
    y = x.new_tensor(labels)
    return x,y


def train(path, tasks, seed, *, limit=96):
    """tasks is an ordered dict of name -> (train rows, dev rows). No test interface."""
    require(1 <= len(tasks) <= 8 and 0 <= limit <= 96 and type(seed) is int and
            0 <= seed < 10**8, "campaign budget")
    spec = dict(version=VERSION, seed=seed, order=list(tasks),
                policy=ImmutableAcceptancePolicy().digest(), data=stable_digest(tasks))
    data = {}
    for name,(fit_rows, dev_rows) in tasks.items():
        require(isinstance(name,str) and 1 <= len(name) <= 48, "name")
        t,d = unpack(fit_rows),unpack(dev_rows)
        require(t[0].size(1) == d[0].size(1), "input widths")
        ids = [tuple(v) for x,_ in (t,d) for v in x.tolist()]
        require(len(set(ids)) == len(ids), "duplicate input or cross-split contamination")
        data[name] = t,d
    db = Ledger(path)

    def advance(state):
        if state is None:
            state = dict(manifest=spec,skills={},cursor=0,events=[],replay=[],frozen=False)
        require(state["manifest"] == spec,"cannot resume changed data, policy or seed")
        if state["frozen"]:
            return None
        name = spec["order"][state["cursor"]]
        t,d = data[name]
        if name not in state["skills"]:
            baseline = fit(*t,[])
            state["skills"][name] = dict(model=baseline, baseline=baseline, failed=[],trials=0)
            event = dict(kind="baseline",target=name,model=baseline)
        else:
            skill = state["skills"][name]
            result = step(t,d,skill,state["replay"],seed+100*state["cursor"]+skill["trials"])
            if result is None:
                state["events"].append(dict(target=name,**repair(t,d,skill)))
                dx,dy = d
                ok = bool((abs(predict(skill["model"],dx)-dy) <= EPS).all())
                event = dict(kind="freeze",target=name,solved_dev=ok,
                             model_digest=stable_digest(skill["model"]))
                state["cursor"] += 1
                state["frozen"] = state["cursor"] == len(tasks)
            else:
                event = dict(kind="experiment",target=name,**result)
        state["events"].append(event)
        return state
    try:
        for _ in range(limit):
            item = db.transaction(advance)
            if item is None or item["frozen"]:
                break
        digest, state = db.load()
        require(state is not None and state["manifest"] == spec,"missing or incompatible campaign")
        return digest,state
    finally:
        db.close()


def export(state):
    """Rebuild the existing VRI memory format from committed events only."""
    require(state["frozen"], "unfinished state")
    memory = ResearchMemory()
    for e in state["events"]:
        if e["kind"] != "experiment":
            continue
        key = stable_digest([e["target"],e["parent"],e["op"],state["manifest"]])
        memory.record_hypothesis(dict(hypothesis_id=key,domain=e["target"],
            hypothesis=f"Adding {e['op']} neurons reduces residual without losing correct cases."))
        memory.record_invention(dict(invention_id=key,invention_kind="feature_network",
                                      model=e["proposal"],strategy_origin="v2_controller"))
        memory.record_experiment(fingerprint=key,experiment_record=dict(invention_id=key,
            hypothesis_id=key,target_domain=e["target"],mechanism_family=e["op"],
            accuracy_gain=(e["after_exact"]-e["before_exact"])/e["n"],
            epistemic_status="development_only", qualified_for_review=False,
            dev_accepted=e["accepted"],retention_measured=False,
            rejection_reasons=["public_development_only" if e["accepted"] else "no_retained_improvement"]))
    return memory.to_dict()
