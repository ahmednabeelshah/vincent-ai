"""Bounded public hybrid role binding experiment; exact old weights, no old training."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path
import random
import time

import torch
from torch import nn

from experiments import factorized_program_planner as old
from experiments.neural_program_planner import (HELDOUT, make_values, load_skills, execute,
                                               answers, plan_correct)
from experiments.specialist_curriculum import SEEDS, admit, filehash, guard, write_json
from vincent.factory.contracts import require, model_state_digest, stable_digest, process_memory_stats
from vincent.research_v2.role_binding import MODES, RelationalSlotPlanner
from vincent.research_v2.search_gate import compare_panel, finalize_family, recommend

ROOT = Path("public-research-v2")
PRIOR = Path("prior-factorized")
LEDGER = Path("docs/research_intelligence/receipts/50319244065-factorized-planner.json")
BASE = "b1400894ad9caa11e35ec56f8b0baf3698fc15c1"
CONTROLS = old.MODES
NEW_FIRST = ("first using A P B", "take A and first P B", "with A first P B")
NEW_SECOND = ("next Q C", "then apply Q to C", "Q C finally")


def semantic(r):
    return (tuple(r["pair"]), tuple(r["values"][:3]))


def panel(phase, width, old_rows, extra_forbidden=()):
    require(phase in ("new_fresh", "novel_stress") and width in (5, 6, 7), "panel firewall")
    if phase == "new_fresh":
        tpl = old.templates("fresh")
    else:
        tpl = []
        for f, s, rev, pos, d in itertools.product(NEW_FIRST, NEW_SECOND, range(2), range(3), old.DIST):
            clauses = [s, f] if rev else [f, s]
            clauses.insert(pos, d)
            tpl.append(" ".join(clauses))
        require(not (set(tpl) & {t for p in ("train", "dev", "fresh", "stress") for t in old.templates(p)}),
                "novel clause templates")
    historical = old.prior_ids(width)
    blocked = {semantic(r) for r in old_rows} | set(extra_forbidden)
    rng = random.Random(7240621 + width + (100 if phase == "novel_stress" else 0))
    result = []
    for pair in old.TEST_PAIRS:
        forbidden = set(historical.get(pair, ())) | {v for p, v in blocked if p == pair}
        order = list(tpl)
        rng.shuffle(order)
        for i in range(32):
            v = make_values(pair, width, rng, forbidden)
            r = old.render(pair, v, order[i % len(order)], (rng.randrange(2), rng.randrange(2)))
            r["width"] = width
            result.append(r)
    require(len({semantic(r) for r in result}) == len(result) and
            not ({semantic(r) for r in result} & blocked), "semantic firewall")
    return result


def train():
    admit()
    start = time.monotonic()
    ROOT.mkdir(exist_ok=False)
    prior = json.loads(LEDGER.read_text())["training"]
    train_rows = old.build("train", 3) + old.build("train", 4)
    dev = old.build("dev", 5)
    require(prior["train_digest"] == stable_digest(train_rows) and
            prior["dev_digest"] == stable_digest(dev), "match baseline input panels")
    x, o, p, l = old.tensors(train_rows)
    groups = old.groups_dev(dev)
    records, raw = [], {}
    for seed in SEEDS:
        for mode in MODES:
            model = RelationalSlotPlanner(seed + 1900, mode)
            init = model_state_digest(model)
            opt = torch.optim.AdamW(model.parameters(), lr=.003, foreach=False)
            rng = torch.Generator().manual_seed(seed + 1901)
            tick = time.monotonic()
            active = set()
            for step in range(old.STEPS):
                idx = torch.randint(len(x), (32,), generator=rng)
                opt.zero_grad(set_to_none=True)
                loss = old.loss_for(model, x[idx], o[idx], p[idx], l[idx])
                require(bool(torch.isfinite(loss)), "finite loss")
                loss.backward()
                active.update(n for n, v in model.named_parameters() if v.grad is not None)
                nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
                if step % 16 == 0:
                    guard(start, 360)
            model.eval().requires_grad_(False)
            good = plan_correct(old.infer(model, dev), dev)
            scores = {k: sum(good[i] for i in ids)/len(ids) for k, ids in groups.items()}
            record = dict(seed=seed, mode=mode, initial_digest=init, digest=model_state_digest(model),
                          parameters=sum(v.numel() for v in model.parameters()),
                          active_parameters=sum(v.numel() for n, v in model.named_parameters() if n in active),
                          dev_scores=scores, updates=old.STEPS, wall_seconds=time.monotonic()-tick)
            require(record["parameters"] <= 32945, "nominal parameter ceiling")
            records.append(record)
            raw[f"{seed}-{mode}"] = model.state_dict()
    torch.save(raw, ROOT/"weights.pt")
    receipt = dict(source=os.environ["GITHUB_SHA"], records=records, baseline=BASE,
                   train_digest=stable_digest(train_rows), dev_digest=stable_digest(dev),
                   updates=len(records)*old.STEPS, old_training_updates_repeated=0,
                   examples=len(records)*old.STEPS*32, weights_sha256=filehash(ROOT/"weights.pt"),
                   wall_seconds=time.monotonic()-start, peak_rss_bytes=process_memory_stats()["peak_rss_bytes"])
    write_json(ROOT/"training.json", receipt)
    print("RESEARCH_V2_TRAIN", json.dumps(receipt, sort_keys=True), flush=True)


def recover(path, receipt, modes, constructor):
    require(filehash(path/"weights.pt") == receipt["weights_sha256"], "weight hash")
    raw = torch.load(path/"weights.pt", map_location="cpu", weights_only=True)
    keys = {f"{s}-{m}" for s in SEEDS for m in modes}
    require(set(raw) == keys and len(receipt["records"]) == len(keys), "snapshot arms")
    models = {}
    for rec in receipt["records"]:
        seed, mode = rec["seed"], rec["mode"]
        require((seed, mode) not in models and f"{seed}-{mode}" in keys, "snapshot records")
        model = constructor(seed+1900, mode)
        model.load_state_dict(raw[f"{seed}-{mode}"], strict=True)
        require(model_state_digest(model) == rec["digest"], "state digest")
        models[seed, mode] = model.eval().requires_grad_(False)
    return models


def evaluate():
    admit()
    start = time.monotonic()
    ledger = json.loads(LEDGER.read_text())
    prior = ledger["training"]
    require(ledger["run"] == 50319244065 and prior["source"] == BASE, "pinned prior")
    require(json.loads((PRIOR/"training.json").read_text()) == prior, "original training receipt")
    require(prior["train_digest"] == stable_digest(old.build("train", 3)+old.build("train", 4))
            and prior["dev_digest"] == stable_digest(old.build("dev", 5)), "prior panel")
    current = json.loads((ROOT/"training.json").read_text())
    require(current["source"] == os.environ["GITHUB_SHA"] and current["train_digest"] == prior["train_digest"]
            and current["dev_digest"] == prior["dev_digest"], "current custody")
    models = recover(PRIOR, prior, CONTROLS, old.FactorizedPlanner)
    models.update(recover(ROOT, current, MODES, RelationalSlotPlanner))
    banks = load_skills()
    frozen_expert = {str(s):{t:model_state_digest(m) for t,m in b.items()} for s,b in banks.items()}
    require(frozen_expert == ledger["terminal"]["frozen_expert_digests"], "expert pins")
    before = {f"{s}-{m}":model_state_digest(v) for (s,m),v in models.items()}
    # Historical panel evaluated for reproducibility only, never new confirmation.
    historical = {phase:[r for w in (5,6,7) for r in old.build(phase,w)] for phase in ("fresh", "stress")}
    require(all(stable_digest(rows) == ledger["terminal"]["groups"][phase]["digest"]
                for phase,rows in historical.items()), "prior evaluation panel")
    exclusion = historical["fresh"]+historical["stress"]+old.build("dev",5)
    new_fresh = [r for w in (5,6,7) for r in panel("new_fresh",w,exclusion)]
    new_stress = [r for w in (5,6,7) for r in panel("novel_stress",w,exclusion,
                                                {semantic(v) for v in new_fresh})]
    require(len({semantic(r) for r in new_fresh+new_stress}) == 2688, "distinct new questions")
    names = (*CONTROLS, *MODES, "oracle_plan")
    summaries, raw, comparisons = {}, {}, []
    family = [(c,m) for c in CONTROLS for m in MODES]
    for phase, rows in {**historical,"new_fresh":new_fresh,"novel_stress":new_stress}.items():
        bits = {m:{"plan":[],"answer":[]} for m in names}
        gold = answers(rows)
        for seed in SEEDS:
            plans = {m:old.infer(models[seed,m],rows) for m in (*CONTROLS,*MODES)}
            plans["oracle_plan"] = [(r["ops"],r["pointers"]) for r in rows]
            for name, pred in plans.items():
                bits[name]["plan"].append([bool(v) for v in plan_correct(pred,rows)])
                bits[name]["answer"].append([bool(v==g) for v,g in zip(execute(banks[seed],pred,rows),gold)])
            guard(start, 360)
        summaries[phase] = dict(questions=len(rows),digest=stable_digest(rows),groups={})
        raw[phase] = dict(question_ids=[stable_digest(semantic(r)) for r in rows],outcomes=bits)
        for group,pairs in (("known_pair",old.TRAIN_PAIRS),("heldout_pair",HELDOUT)):
            ids = [i for i,r in enumerate(rows) if tuple(r["pair"]) in pairs]
            sliced = {m:{k:[[seq[i] for i in ids] for seq in v] for k,v in b.items()} for m,b in bits.items()}
            accuracy = {m:{k:sum(map(sum,v))/(len(SEEDS)*len(ids)) for k,v in b.items()} for m,b in sliced.items()}
            summaries[phase]["groups"][group] = dict(questions=len(ids),accuracy=accuracy,
                per_seed={m:{k:[sum(x)/len(ids) for x in v] for k,v in b.items()} for m,b in sliced.items()})
            if phase in historical:
                prior_accuracy = ledger["terminal"]["groups"][phase]["groups"][group]["accuracy"]
                for m in (*CONTROLS, "oracle_plan"):
                    require(accuracy[m] == prior_accuracy[m], "baseline outcome parity")
                continue
            for kind in ("plan","answer"):
                res = compare_panel(question_ids=[raw[phase]["question_ids"][i] for i in ids],seeds=SEEDS,
                      outcomes={m:sliced[m][kind] for m in (*CONTROLS,*MODES)},family=family)
                comparisons.append(dict(label=f"{phase}/{group}/{kind}",**res))
                guard(start,360)
    rows = finalize_family(comparisons)
    require(before == {f"{s}-{m}":model_state_digest(v) for (s,m),v in models.items()}, "planner drift")
    require(frozen_expert == {str(s):{t:model_state_digest(m) for t,m in b.items()} for s,b in banks.items()},
            "expert drift")
    receipt = dict(source=os.environ["GITHUB_SHA"],baseline_run=50319244065,baseline_reproduced=True,
                   seeds=list(SEEDS),groups=summaries,comparisons=rows,
                   recommendations=[recommend(rows,m,CONTROLS) for m in MODES],
                   new_questions=2688,historical_questions=2688,baseline_updates=0,specialist_updates=0,
                   candidate_updates=current["updates"],parameter_compute_note="matched draws and updates; candidate pair exact nominal count; old baseline parameter ceiling, not exact FLOPs",
                   actual_617m_training=False,private_acceptance=False,auto_promoted=False,
                   wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"],
                   frozen_expert_digests=frozen_expert,paired_outcomes_digest=stable_digest(raw))
    write_json(ROOT/"paired-outcomes.json", raw)
    write_json(ROOT/"final-receipt.json",receipt)
    print("RESEARCH_V2_RESULT",json.dumps(receipt,sort_keys=True),flush=True)
