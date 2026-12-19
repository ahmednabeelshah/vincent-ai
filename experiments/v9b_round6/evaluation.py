"""Private item-level evidence stays in memory or in the leased research journal."""
from collections import Counter
from decimal import Decimal
from pathlib import Path
import sys

import torch
from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import digest
from experiments.v9b_r3.frozen_parent_diagnostic import classify, answer_span, PANEL
from experiments.v9b_round5.diagnostics import probe
from experiments.v9b_round5.scope import require_fixture_scope
from vincent.neural_fusion.paired_checkpoint_eval import (
    batch_greedy, numeric_answer, build_panels, fresh_tasks, score_pairs)


@torch.inference_mode()
def measure(model, tok, tasks, guard, batch=3):
    """Keep original numerical parser. Labels are never supplied to decoding."""
    require(0 < len(tasks) <= 176 and len({t["id"] for t in tasks}) == len(tasks),
            "incomplete task identities")
    model.eval()
    outputs = batch_greedy(model,tok,[t["prompt"] for t in tasks],
                           max_new_tokens=64,batch_size=batch,progress_check=guard)
    stop = {tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    categories, families, bits = Counter(), Counter(), []
    for task, out in zip(tasks,outputs,strict=True):
        text = out["generated_text"]
        good = numeric_answer(text) == Decimal(task["expected"])
        bits.append(good)
        families[task["family"]] += int(good)
        categories[classify(text, task["expected"], numeric_answer)] += 1
        categories["limit_reached"] += int(out["generated_ids"][-1] not in stop)
        categories["single_answer_line"] += int(len(text.strip().splitlines()) == 1 and
                                                 numeric_answer(text) is not None)
    return dict(bits=bits, family_correct=dict(families), categories=dict(categories),
                identity=digest(tasks), batch=batch, n=len(tasks), correct=sum(bits))


def summary(score):
    return {k:v for k,v in score.items() if k not in ("identity","bits")}


@torch.inference_mode()
def diagnose(model, tok, curriculum, guard):
    """First causal decoding failure vs teacher-forced readout and bank interventions."""
    require_fixture_scope(False)
    model.eval()
    stats = Counter()
    margins = []
    for task in curriculum.tasks:
        guard()
        prefix = task["prompt"]
        ids, p = answer_span(tok, prefix, "ANSWER: " + task["expected"], model.max_seq_len)
        x = torch.tensor([ids])
        z = model(x)["logits"][0,p-1:-3]
        truth = x[0,p:-2]
        require(len(z) == len(truth) and torch.isfinite(z).all(), "teacher boundary")
        first = (z.argmax(-1) != truth).nonzero()
        stats["conditional_hits"] += int((z.argmax(-1)==truth).sum())
        stats["content_tokens"] += len(truth)
        if len(first):
            pos = int(first[0])
            preceding = tok.decode(ids[p:p+pos])
            stats["before_numeric_content" if not preceding.strip().startswith("ANSWER:")
                  else "numeric_continuation"] += 1
            margins.append(float(z[pos,truth[pos]]-z[pos].max()))
        else:
            stats["full_content_hits"] += 1
        # Single-row greedy must agree through first divergence under causal masking.
        output = batch_greedy(model,tok,[prefix],batch_size=1,max_new_tokens=64,progress_check=guard)[0]
        expected = len(truth) if not len(first) else int(first[0])+1
        stats["prefix_path_disagreements"] += int(
            output["generated_ids"][:expected] != z.argmax(-1).tolist()[:expected])
        stats[classify(output["generated_text"],task["expected"],numeric_answer)] += 1
    # Controlled changes on training-only rows. No influence on selection data.
    results = []
    for index in (0,10):
        guard()
        report = probe(model, curriculum.current[index], pairs=2, check=guard)
        require(len(report["banks"]) == 27 and len(report["blocks"]) == 56,"probe coverage")
        results.append(report)
    return dict(status="R6_DIAGNOSTIC_COMPLETE", localization=dict(stats),
                mean_first_error_margin=sum(margins)/len(margins) if margins else None,
                banks_and_blocks=results, optimizer_steps=0, acceptance_opened=False)


def _custodian():
    here = Path(__file__).resolve().parents[1]/"v9b_r3"
    sys.path.insert(0,str(here))
    try:
        import acceptance
        require(Path(acceptance.__file__).resolve()==here/"acceptance.py","wrong evaluator")
        return acceptance
    finally:
        sys.path.remove(str(here))


def historical(volume, parent, candidate, tok, lock, guard):
    """Frozen selection only. Six independent greedy sentinels on each model."""
    require_fixture_scope(False)
    from bridge.private_v9b_bundle import INPUTS
    from vincent.neural_fusion.vincent_native.training_and_datasets import (
        load_verified_trading_corpus, load_pinned_validation)
    gate = _custodian()
    gate.validate_lock(lock)
    train,_ = load_verified_trading_corpus(volume/INPUTS/"corpus")
    validation,_ = load_pinned_validation(volume/INPUTS/"validation")
    tasks,info = build_panels(train,validation)
    require(info["task_sha256"] == PANEL and len(tasks)==176, "historical drift")
    def generate(m):
        outputs = batch_greedy(m, tok, [t["prompt"] for t in tasks],batch_size=4,
                               max_new_tokens=64,progress_check=guard)
        for i in (0,31,32,103,104,175):
            guard()
            one = m.generate(tok, tasks[i]["prompt"], max_new_tokens=64, temperature=0.0)
            require(one["generated_ids"]==outputs[i]["generated_ids"], "single generation drift")
        return {t["id"]:o for t,o in zip(tasks,outputs,strict=True)}
    a, b = generate(parent.eval()), generate(candidate.eval())
    evidence = gate.fixed_pairs(tasks,a,b,lock)
    counts = score_pairs(tasks,list(a.values()),list(b.values()))["overall"]
    return dict(status="R6_HISTORICAL_MEASURED", fixed=evidence, paired=counts,
                promotion_allowed=False)


def independent(bundle):
    """Custodian-side scoring of already independently verified private predictions."""
    require_fixture_scope(False)
    gate = _custodian()
    lock, receipt = bundle["lock"], bundle["receipt"]
    require(receipt["frozen_candidate"] == lock["candidate"] and
            gate.digest(bundle["control_manifest"]) == lock["all_control_hashes"] and
            bundle["control_manifest"].keys() == bundle["controls"].keys() and
            all(gate.sha64(h) for h in bundle["control_manifest"].values()) and
            bundle["unsupported"] == {"tested":128,"assertions":0,"increase":0},
            "frozen controls, candidate or unsupported test")
    result = gate.review(**{k:v for k,v in bundle.items() if k not in ("unsupported","control_manifest")})
    return dict(status="R6_CUSTODIAN_REVIEW", result=result, promotion_allowed=False)
