"""One bounded stage of a private, non-promotable paired experiment.

Only the coordinator can supply a verified exclusive lease. The same committed
checkpoint can be read repeatedly, but a completed stage cannot be repeated.
"""
import copy
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from bridge.private_v9b_bundle import MANIFEST
from experiments.v9b_engine.checkpoint import sha
from experiments.v9b_engine.resources import require, available_memory, MIB
from experiments.v9b_engine.workload import digest, tensors
from experiments.v9b_round5.scope import require_fixture_scope
from vincent.neural_fusion.paired_checkpoint_eval import fresh_tasks
from .controller import assess, STAGES, SEEDS, losses, validate
from .evaluation import measure, summary
from .lineage import Lineage, ROOT
from .repair import update, ARMS


def schedule(step, policy="fixed", risk=0.):
    require(type(step) is int and 0 <= step < STAGES[-1] and 0 <= risk <= 1,
            "invalid schedule")
    require(policy in ("fixed","adaptive"), "unregistered policy")
    base = 1e-5 * min(1., math.sqrt(25/(step+1)))
    return base if policy=="fixed" else base*(1.-.5*risk)


def protocol(cur, tok, seed, batch, policy):
    pkg = Path(__file__).resolve().parent
    root = pkg.parents[1]
    files = [pkg/f"{s}.py" for s in ("training","repair","lineage","controller","data","evaluation")]
    files += [root/p for p in (
        "experiments/v9b_round5/learning.py","experiments/v9b_round5/curriculum.py",
        "vincent/neural_fusion/paired_checkpoint_eval.py","vincent/neural_fusion/expanded_fusion.py",
        "vincent/neural_fusion/vincent_native/architecture.py","vincent/neural_fusion/vincent_native/tokenizer.py",
        "experiments/v9b_engine/objective.py","experiments/v9b_engine/workload.py",
        "experiments/v9b_r3/round45_data_boundary.py")]
    return dict(parent=MANIFEST,source=digest([(str(p.relative_to(root)),sha(p)) for p in files]),
                curriculum=cur.fingerprint(), tokenizer=tok.sha256(), seed=seed,batch=batch,
                schedule=policy,optimizer="fp32-adamw-reentrant-1e-5",tokens=64,
                threads=torch.get_num_threads(),torch=str(torch.__version__))


def allocate():
    # Batch policy is part of the protocol. Do not silently change it on resume.
    free = available_memory()
    require(free >= 3200*MIB, "hold for student, moments, gradients and scratch")
    return 3 if free >= 4400*MIB else 1


def _trace(progress, current, replay, lr):
    return digest([progress["trajectory"],current.key,replay.key,lr])


def _evaluate(m,tok,cur,guard,batch):
    return dict(transfer=measure(m,tok,cur.tasks,guard,batch),
                dev=measure(m,tok,fresh_tasks(seed=261219,per_family=4),guard,3))


def _authorized(stage, arm, seed, history, bound, scope):
    require(stage in STAGES and seed in SEEDS and arm in ARMS, "unknown trial")
    keys = [validate(r) for r in history]
    require(len(keys) == len(set(keys)) and (stage,seed,arm) not in keys, "duplicate trial")
    require(all(r["scope"]==scope and r["step"] <= stage for r in history),"foreign history")
    prior = MANIFEST
    for previous in STAGES[:STAGES.index(stage)]:
        earlier = [r for r in history if r["step"] <= previous]
        choice = assess(earlier,previous,budget_s=bound,scope=scope)
        require(choice["review_arm"] and arm in ("control",choice["review_arm"]),
                "no eligible stage extension")
        prior = next(r["checkpoint"] for r in earlier if
                     (r["step"],r["seed"],r["arm"])==(previous,seed,arm))
    return prior


def advance(parent,tok,cur,guard,log,*,arm,seed,target,history,config,
            expected,policy="fixed",budget_s=2400,fixture=False):
    """Disposable student with bounded resumption. Caller retains the private record."""
    require_fixture_scope(fixture)
    require(log.fixture is fixture and 0 < budget_s <= 2400 and policy == config["schedule"]
            and config["seed"]==seed and log.config == digest(dict(protocol=config,arm=arm)),
            "incorrect run binding")
    require(config==protocol(cur,tok,seed,config["batch"],policy),"input or code drift")
    scope = "fixture" if fixture else "private"
    prior = _authorized(target,arm,seed,history,budget_s,scope)
    require(all(r["protocol"]==digest(config) for r in history if r["seed"]==seed),
            "trial history belongs to another protocol")
    tic = time.monotonic()
    started = tic
    student = copy.deepcopy(parent,{id(b):b for b in parent.buffers()}).requires_grad_(True)
    original = tensors(parent.state_dict().items())
    opt = torch.optim.AdamW(student.parameters(),lr=1e-5,foreach=False,fused=False)
    head = log.restore(student,opt,expected_sha256=expected)
    if head:
        progress = copy.deepcopy(head["progress"])
        step = head["step"]
        require(step < target and not progress["rejected"], "terminal or duplicate stage")
        if step in STAGES:
            require(prior==head["sha256"] and step==STAGES[STAGES.index(target)-1],
                    "different stage parent")
            progress.update(elapsed=0., previous=prior)
        else:
            require(progress["previous"] == prior and step < target, "wrong continuation")
    else:
        require(prior==MANIFEST and target==10, "missing preceding checkpoint")
        torch.random.default_generator.manual_seed(seed)
        random.seed(seed)
        np.random.seed(seed)
        step = 0
        base = _evaluate(student,tok,cur,guard,config["batch"])
        require(fixture or (base["dev"]["correct"]==1 and
                base["dev"]["family_correct"].get("scanner")==1 and
                base["dev"]["categories"].get("parsed_wrong",0)==34),"control drift")
        progress = dict(previous=prior,curve={"0":base},risk={},trajectory=digest(config),
                        elapsed=0.,rejected=False,updates=[])
    latest = step
    def persist():
        nonlocal tic, head, latest
        guard()
        require(tensors(parent.state_dict().items())==original, "parent mutated")
        progress["elapsed"] += time.monotonic()-tic
        head = log.save(student,opt,step,copy.deepcopy(progress))
        latest = step
        tic = time.monotonic()
    while step < target:
        guard()
        # Leave space for one bounded save. Hard interruption resumes the last marker.
        if time.monotonic()-started > budget_s*.80:
            if step>latest:
                persist()
            return dict(status="PAUSED",step=step,checkpoint=head["sha256"] if head else prior)
        active = policy=="adaptive"
        current,replay = cur.sample(seed,step,progress["risk"],adaptive=active)
        lr = schedule(step,policy,progress["risk"].get(replay.domain,0.))
        opt.param_groups[0]["lr"] = lr
        info = update(student,opt,[current],[replay],arm,step=step)
        step += 1
        progress["trajectory"] = _trace(progress,current,replay,lr)
        for row,ce in ((current,info["ce"]),(replay,info["replay_ce"])):
            risks = progress["risk"]
            risks[row.domain] = .8*risks.get(row.domain,0.) + .2*(1.-math.exp(-ce))
        progress["updates"].append([step,lr,info["ce"],info["replay_ce"],info["norm"]])
        if step==5:
            score = measure(student,tok,cur.tasks,guard,config["batch"])
            progress["curve"]["5"] = dict(transfer=score)
            if losses(progress["curve"]["0"]["transfer"]["bits"],score["bits"]):
                progress["rejected"] = True
            persist()
            if progress["rejected"]:
                return dict(status="REJECT_EARLY_FORGETTING",step=5,checkpoint=head["sha256"])
    scores = _evaluate(student,tok,cur,guard,config["batch"])
    curve = progress["curve"]
    first = curve["5"]["transfer"]["bits"][:4]
    progress["rejected"] = bool(losses(first,scores["transfer"]["bits"][:4]) or
        any(losses(point[k]["bits"],scores[k]["bits"]) for point in curve.values()
            for k in ("transfer","dev") if k in point))
    curve[str(step)] = scores
    persist()
    record = stage_record(head,config,arm,scope)
    return dict(status="REJECT_REGRESSION" if progress["rejected"] else "STAGE_COMPLETE",
                record=record, curve={n:{k:summary(v) for k,v in x.items()} for n,x in curve.items()},
                checkpoint=head["sha256"], step=step)


def stage_record(head,config,arm,scope):
    """Rebuild the exact private row from a verified journal receipt, without generation."""
    step = head["step"]
    progress = head["progress"]
    curve = progress["curve"]
    require(step in STAGES and str(step) in curve,"incomplete measurement")
    scores = curve[str(step)]
    first = curve["5"]["transfer"]["bits"][:4]
    prior = progress["previous"]
    record = dict(arm=arm,seed=config["seed"],step=step,scope=scope,protocol=digest(config),
        trajectory=progress["trajectory"],checkpoint=head["sha256"],previous=prior,
        seconds=progress["elapsed"],stable=not progress["rejected"],first=first,
        dev=scores["dev"]["bits"],transfer=scores["transfer"]["bits"],
        parent_transfer=curve["0"]["transfer"]["bits"],parent_dev=curve["0"]["dev"]["bits"])
    if scope=="private":
        validate(record)
    return record


def run_stage(model,tok,cur,guard,lease,*,arm,seed,target,history,expected,
              batch,policy="fixed",budget_s=2400):
    require_fixture_scope(False)
    require(batch in (1,3) and batch<=allocate() and policy in ("fixed","adaptive"),
            "matched pilot policy")
    # Adaptive draws are a separate ablation. Divergent trajectories cannot
    # satisfy the fixed paired controller and never unlock longer runs.
    require(policy=="fixed" or target==10, "adaptive ablation is pilot only")
    config = protocol(cur,tok,seed,batch,policy)
    run_id = digest(dict(protocol=config,arm=arm))
    with Lineage(ROOT/run_id, MANIFEST,dict(protocol=config,arm=arm),lease=lease) as log:
        return advance(model,tok,cur,guard,log,arm=arm,seed=seed,target=target,history=history,
                       config=config,expected=expected,policy=policy,budget_s=budget_s)
