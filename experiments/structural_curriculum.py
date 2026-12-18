"""Bounded public role-supervised continuation: structural diversity versus replay.
Prior models remain frozen. No actual-model execution or promotion.
"""
from __future__ import annotations
import copy
import itertools
import json
import os
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from experiments import factorized_program_planner as old, research_v2 as prior_v2
from experiments.neural_program_planner import HELDOUT, make_values, load_skills, execute, answers, plan_correct
from experiments.specialist_curriculum import SEEDS, admit, filehash, guard, write_json
from vincent.factory.contracts import require, stable_digest, model_state_digest, process_memory_stats
from vincent.research_v2.search_gate import compare_panel, finalize_family

ROOT = Path("public-structural-curriculum")
ARCHIVE = Path("docs/research_intelligence/receipts/50349524459-research-v2.json")
PARENT = "role_supervised"
ARMS = ("replay", "diverse", "progressive", "protected", "compute_matched")
STEPS = 384
TRAIN_FIRST = (*old.NEW_FIRST, *prior_v2.NEW_FIRST)
TRAIN_SECOND = (*old.NEW_SECOND, *prior_v2.NEW_SECOND)
TEST_FIRST = ("first from A P B", "begin by P B with A", "start with A and P B")
TEST_SECOND = ("apply Q to C then", "finally apply Q to C", "Q C next")
CONTROLS = old.MODES
FAMILY = ([(PARENT, a) for a in ARMS] +
          [("replay", a) for a in ARMS if a != "replay"] +
          [("compute_matched", "protected")])


def compose(first, second):
    out = []
    for f, s, rev, pos, d in itertools.product(first, second, range(2), range(3), old.DIST):
        clauses = [s, f] if rev else [f, s]
        clauses.insert(pos, d)
        out.append(" ".join(clauses))
    require(len(set(out)) == len(out), "unique structure")
    return out


def template_sets():
    replay = old.templates("train")
    diverse = compose(TRAIN_FIRST, TRAIN_SECOND)
    fresh = old.templates("fresh")
    stress = compose(TEST_FIRST, TEST_SECOND)
    require(not (set(replay) & set(diverse)), "distinct augmentation")
    require(not ((set(replay) | set(diverse)) & (set(fresh) | set(stress))), "held-out structure")
    historical = set(t for phase in ("train", "dev", "fresh", "stress") for t in old.templates(phase))
    historical.update(compose(prior_v2.NEW_FIRST, prior_v2.NEW_SECOND))
    require(not (set(stress) & historical), "new stress templates")
    return replay, diverse, fresh, stress


def prior_models():
    ledger = json.loads(prior_v2.LEDGER.read_text())
    require(ledger["run"] == 50319244065 and ledger["training"]["source"] == prior_v2.BASE, "pinned parent")
    receipt = ledger["training"]
    require(receipt == json.loads((prior_v2.PRIOR/"training.json").read_text()), "parent receipt")
    require(receipt["train_digest"] == stable_digest(old.build("train",3)+old.build("train",4)) and
            receipt["dev_digest"] == stable_digest(old.build("dev",5)), "parent input provenance")
    return prior_v2.recover(prior_v2.PRIOR, receipt, old.MODES, old.FactorizedPlanner), ledger


def training_rows():
    rp, aug, _, _ = template_sets()
    replay, diverse = [], []
    for width in (3,4):
        hist = old.prior_ids(width)
        for r in old.build("train",width):
            hist.setdefault(tuple(r["pair"]),set()).add(tuple(r["values"][:3]))
        rng = random.Random(982601+width)
        for pair in old.TRAIN_PAIRS:
            forbidden = set(hist.get(pair,()))
            r_order, a_order = list(rp), list(aug)
            rng.shuffle(r_order)
            rng.shuffle(a_order)
            for i in range(128):
                values = make_values(pair,width,rng,forbidden)
                alias = rng.randrange(2), rng.randrange(2)
                for rows, order in ((replay,r_order),(diverse,a_order)):
                    row = old.render(pair,values,order[i % len(order)],alias)
                    row["width"] = width
                    rows.append(row)
    a, b = [prior_v2.semantic(r) for r in replay], [prior_v2.semantic(r) for r in diverse]
    require(a == b and len(set(a)) == len(a) == 2560,"paired fresh training identities")
    return replay, diverse


def diverse_count(arm, step):
    require(arm in ARMS and 0 <= step < STEPS, "schedule scope")
    if arm == "replay":
        return 0
    if arm == "diverse":
        return 16
    return (8,24,24,8)[step//(STEPS//4)]


def kl_weight(arm):
    require(arm in ARMS, "KL arm")
    return .25 if arm == "protected" else 0.0


def replay_kl(model, teacher, x):
    # Match frozen parent distributions, using only the replay TRAIN input.
    with torch.no_grad():
        t = teacher(x)
    s = model(x)
    # Masked locations are represented by finite -1e9 logits in the parent.
    return sum(F.kl_div(F.log_softmax(s[i],-1),F.log_softmax(t[i],-1),
                        log_target=True,reduction="batchmean") for i in (0,1))


def train():
    admit()
    start = time.monotonic()
    ROOT.mkdir(exist_ok=False)
    parents, _ = prior_models()
    before = {f"{s}-{m}":model_state_digest(v) for (s,m),v in parents.items()}
    replay, diverse = training_rows()
    rr, aa = old.tensors(replay), old.tensors(diverse)
    dev = old.build("dev",5)  # historical diagnostic only; no model selection
    records, raw = [], {}
    for seed in SEEDS:
        teacher = parents[seed,PARENT]
        for arm in ARMS:
            model = copy.deepcopy(teacher).requires_grad_(True).train()
            initial = model_state_digest(model)
            require(initial == before[f"{seed}-{PARENT}"],"exact shared parent")
            opt = torch.optim.AdamW(model.parameters(),lr=.0015,foreach=False)
            rng = torch.Generator().manual_seed(seed+9271)
            total_diverse = teacher_examples = 0
            tick = time.monotonic()
            for step in range(STEPS):
                n = diverse_count(arm,step)
                # Same 32 underlying semantic draws each step in all arms.
                ids = torch.randint(len(replay),(32,),generator=rng)
                k = 32-n
                batch = tuple(torch.cat((r[ids[:k]],a[ids[k:]])) for r,a in zip(rr,aa))
                opt.zero_grad(set_to_none=True)
                loss = old.loss_for(model,*batch)
                if arm in ("protected", "compute_matched"):
                    # The zero-weight control runs the identical teacher/student KL path.
                    # protected vs compute_matched isolates regularization from extra compute.
                    loss = loss + kl_weight(arm) * replay_kl(model,teacher,batch[0][:k])
                    teacher_examples += k
                require(bool(torch.isfinite(loss)),"finite loss")
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
                total_diverse += n
                if step % 16 == 0:
                    guard(start,360)
            model.eval().requires_grad_(False)
            good = plan_correct(old.infer(model,dev),dev)
            groups = old.groups_dev(dev)
            records.append(dict(seed=seed,mode=arm,initial_digest=initial,digest=model_state_digest(model),
                parameters=sum(p.numel() for p in model.parameters()),updates=STEPS,
                diverse_examples=total_diverse,replay_examples=32*STEPS-total_diverse,
                extra_teacher_examples=teacher_examples,extra_student_examples=teacher_examples,
                dev_scores={k:sum(good[i] for i in ix)/len(ix) for k,ix in groups.items()},
                regularization_weight=kl_weight(arm),
                wall_seconds=time.monotonic()-tick))
            raw[f"{seed}-{arm}"] = model.state_dict()
    require(before == {f"{s}-{m}":model_state_digest(v) for (s,m),v in parents.items()},"frozen parent drift")
    torch.save(raw, ROOT/"weights.pt")
    receipt = dict(source=os.environ["GITHUB_SHA"],parent_run=50319244065,parent_mode=PARENT,
        parents=before,train_replay_digest=stable_digest(replay),train_diverse_digest=stable_digest(diverse),
        records=records,updates=len(records)*STEPS,examples=len(records)*STEPS*32,
        old_updates_repeated=0,optimizer="fresh AdamW, parent optimizer not available",
        weights_sha256=filehash(ROOT/"weights.pt"),wall_seconds=time.monotonic()-start,
        peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"training.json",receipt)
    print("STRUCTURAL_TRAIN",json.dumps(receipt,sort_keys=True),flush=True)


def evaluation_panels():
    _,_,fresh_tpl,stress_tpl = template_sets()
    ledger = json.loads(prior_v2.LEDGER.read_text())
    earlier = json.loads(ARCHIVE.read_text())
    require(earlier["run"] == 50349524459 and earlier["source"] == "b5bcbb4366cd0990a8a48a103640a96cfbb68444"
            and earlier["conclusion"] == "success","previous campaign pin")
    historical = {ph:[r for w in (5,6,7) for r in old.build(ph,w)] for ph in ("fresh","stress")}
    require(all(stable_digest(rows)==ledger["terminal"]["groups"][ph]["digest"]
                for ph,rows in historical.items()),"original panel hashes")
    exclusion = historical["fresh"]+historical["stress"]+old.build("dev",5)
    v2fresh = [r for w in (5,6,7) for r in prior_v2.panel("new_fresh",w,exclusion)]
    v2stress = [r for w in (5,6,7) for r in prior_v2.panel("novel_stress",w,exclusion,
                {prior_v2.semantic(v) for v in v2fresh})]
    require(all(stable_digest(rows)==earlier["terminal"]["groups"][ph]["digest"]
                for ph,rows in (("new_fresh",v2fresh),("novel_stress",v2stress))),"previous new panel hashes")
    blocked = {prior_v2.semantic(r) for r in exclusion+v2fresh+v2stress}
    rp,aug = training_rows()
    blocked.update(prior_v2.semantic(r) for r in rp+aug)
    panels = {}
    new_ids = set()
    for phase,tpl in (("fresh",fresh_tpl),("novel_stress",stress_tpl)):
        rows=[]
        for width in (5,6,7):
            hist=old.prior_ids(width)
            rng=random.Random(982604+width+(100 if phase=="novel_stress" else 0))
            for pair in old.TEST_PAIRS:
                forbidden=set(hist.get(pair,())) | {v for p,v in blocked|new_ids if p==pair}
                order=list(tpl)
                rng.shuffle(order)
                for i in range(32):
                    values=make_values(pair,width,rng,forbidden)
                    r=old.render(pair,values,order[i % len(order)],(rng.randrange(2),rng.randrange(2)))
                    r["width"]=width
                    key=prior_v2.semantic(r)
                    require(key not in blocked|new_ids,"semantic firewall")
                    new_ids.add(key)
                    rows.append(r)
        require(len(rows)==1344 and len({r["text"] for r in rows})==1344,"panel size")
        panels[phase]=rows
    require(len(new_ids)==2688,"new questions")
    return panels


def evaluate():
    admit()
    start=time.monotonic()
    models,ledger=prior_models()
    current=json.loads((ROOT/"training.json").read_text())
    rp,aug=training_rows()
    require(current["source"]==os.environ["GITHUB_SHA"] and
            current["train_replay_digest"]==stable_digest(rp) and current["train_diverse_digest"]==stable_digest(aug),
            "continuation source/panels")
    require(current["parents"]=={f"{s}-{m}":model_state_digest(v) for (s,m),v in models.items()},"parent weights")
    require(all(r["initial_digest"]==current["parents"][f"{r['seed']}-{PARENT}"] for r in current["records"]),
            "child lineage")
    models.update(prior_v2.recover(ROOT,current,ARMS,lambda seed,arm:old.FactorizedPlanner(seed,PARENT)))
    before={f"{s}-{m}":model_state_digest(v) for (s,m),v in models.items()}
    banks=load_skills()
    experts={str(s):{k:model_state_digest(m) for k,m in bank.items()} for s,bank in banks.items()}
    require(experts==ledger["terminal"]["frozen_expert_digests"],"frozen experts")
    names=(*CONTROLS,*ARMS,"oracle_plan")
    groups, raw, comparisons={}, {}, []
    for phase,rows in evaluation_panels().items():
        bits={a:{"plan":[],"answer":[]} for a in names}
        gold=answers(rows)
        for seed in SEEDS:
            plans={a:old.infer(models[seed,a],rows) for a in (*CONTROLS,*ARMS)}
            plans["oracle_plan"]=[(r["ops"],r["pointers"]) for r in rows]
            for name,pred in plans.items():
                bits[name]["plan"].append([bool(v) for v in plan_correct(pred,rows)])
                bits[name]["answer"].append([bool(v==g) for v,g in zip(execute(banks[seed],pred,rows),gold)])
            guard(start,360)
        question_ids=[stable_digest(prior_v2.semantic(r)) for r in rows]
        raw[phase]=dict(question_ids=question_ids,outcomes=bits)
        groups[phase]=dict(questions=len(rows),digest=stable_digest(rows),groups={})
        for group,pairs in (("known_pair",old.TRAIN_PAIRS),("heldout_pair",HELDOUT)):
            ids=[i for i,r in enumerate(rows) if tuple(r["pair"]) in pairs]
            sliced={a:{k:[[seq[i] for i in ids] for seq in v] for k,v in b.items()} for a,b in bits.items()}
            accuracy={a:{k:sum(map(sum,v))/(len(SEEDS)*len(ids)) for k,v in b.items()} for a,b in sliced.items()}
            groups[phase]["groups"][group]=dict(questions=len(ids),accuracy=accuracy,
                per_seed={a:{k:[sum(x)/len(ids) for x in v] for k,v in b.items()} for a,b in sliced.items()})
            for metric in ("plan","answer"):
                family=list(FAMILY)
                if (phase,group,metric)==("novel_stress","heldout_pair","plan"):
                    family.extend((control,a) for control in ("global","latent_factorized") for a in ARMS)
                used={a for p in family for a in p}
                res=compare_panel(question_ids=[question_ids[i] for i in ids],seeds=SEEDS,
                    outcomes={a:sliced[a][metric] for a in used},family=family)
                comparisons.append(dict(label=f"{phase}/{group}/{metric}",**res))
                guard(start,360)
    results=finalize_family(comparisons)
    require(len(results)==90,"predeclared comparison count")
    recommendations=[]
    for a in ARMS:
        controls=(*CONTROLS,*(("replay",) if a!="replay" else ()),
                  *(("compute_matched",) if a=="protected" else ()))
        primary=[r for r in results if r["candidate"]==a and r["panel"]=="novel_stress/heldout_pair/plan"]
        primary_pass=all(any(r["control"]==c and r["exploratory_superiority"] for r in primary) for c in controls)
        no_drop=all(g["accuracy"][a][k]>=g["accuracy"][c][k]-.02
                    for ph in groups.values() for g in ph["groups"].values() for k in ("plan","answer") for c in controls)
        recommendations.append(dict(candidate=a,primary_superiority=primary_pass,no_observed_drop_over_2pp=no_drop,
            role="diagnostic_control" if a=="compute_matched" else "candidate",
            status="diagnostic_control" if a=="compute_matched" else ("exploratory_followup" if primary_pass and no_drop else "hold"),
            auto_promoted=False))
    require(before=={f"{s}-{m}":model_state_digest(v) for (s,m),v in models.items()},"planner drift")
    require(experts=={str(s):{k:model_state_digest(m) for k,m in bank.items()} for s,bank in banks.items()},"expert drift")
    out=dict(source=os.environ["GITHUB_SHA"],groups=groups,comparisons=results,recommendations=recommendations,
        seeds=list(SEEDS),parent_run=50319244065,previous_negative_run=50349524459,
        candidate_updates=current["updates"],new_questions=2688,baseline_updates=0,specialist_updates=0,
        actual_617m_training=False,private_acceptance=False,auto_promoted=False,
        frozen_expert_digests=experts,paired_outcomes_digest=stable_digest(raw),
        parameter_compute_note="replay/diverse/progressive controls as before; protected and compute_matched share progressive batches and identical teacher/student KL compute, differing only in KL weight (0.25 vs 0.0)",
        wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"paired-outcomes.json",raw)
    write_json(ROOT/"final-receipt.json",out)
    print("STRUCTURAL_RESULT",json.dumps(out,sort_keys=True),flush=True)
