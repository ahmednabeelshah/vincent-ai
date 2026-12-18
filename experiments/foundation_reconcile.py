"""Recover one precise interrupted public VRI terminal receipt, no training.

Preserve original bit-exact same-runner score gate. Cross-hardware score
reconciliation is a distinct diagnostic with exact parameter digest, bounded
floating-point drift, robust rank margin and an independent scalar reference.
Not private acceptance, native model continuation, or numeric bitwise parity.
"""
import json
import math
import os
from pathlib import Path

import torch
from vincent.factory.contracts import require,stable_digest,model_state_digest
from vincent.vri.memory import ResearchMemory
from vincent.vri.neural_outcome import NeuralOutcomeProposer,features,GRAMMAR,FIXED
from experiments.foundation_lifecycle import claim,finalize,events,TOTAL_CAP

ORIGINAL_RUN=50301272149
ORIGINAL_JOB=155156016023
SOURCE="d82dca0deda049e53654003dabace2e7b2b77a7c"
MEMORY_PIN="c1a309cb77fed2a5b617af5ef6d76f307273ce829817ff018b87171554beeafa"
RECEIPT=Path("docs/research_intelligence/receipts/foundation_50301272149_phase2.json")
# Conservative fixed float32 forward-score envelope. A winning margin smaller
# than twice this bound cannot be resolved safely and remains on HOLD.
ABS_BOUND=1e-6

def reference_scores(state):
    def linear(vals,prefix):
        return [math.fsum([float(b)]+[float(w)*float(x) for w,x in zip(row,vals)])
                for row,b in zip(state[prefix+".weight"],state[prefix+".bias"])]
    values=[]
    for g in GRAMMAR:
        a=[math.tanh(x) for x in linear(features(g,96),"net.0")]
        b=[math.tanh(x) for x in linear(a,"net.2")]
        z=linear(b,"net.4")[0]
        values.append(1./(1.+math.exp(-z)))
    return values

def reconcile_proposal(record):
    model=NeuralOutcomeProposer()
    model.load_state_dict({k:torch.tensor(v,dtype=torch.float32) for k,v in record["state"].items()},strict=True)
    require(model_state_digest(model)==record["state_digest"],"neural parameter digest mismatch")
    model.eval()
    with torch.inference_mode():
        got=model(torch.tensor([features(g,96) for g in GRAMMAR],dtype=torch.float32)).tolist()
    ref=reference_scores(record["state"]);old=record["scores"]
    require(len(got)==len(old)==len(ref)==len(GRAMMAR) and all(math.isfinite(x) for x in got+old+ref),"invalid scores")
    drift=max(abs(x-y) for x,y in zip(got,old))
    scalar=max(abs(x-y) for x,y in zip(ref,old))
    winner=lambda xs:max(range(len(xs)),key=lambda i:(xs[i],-i))
    sorted_old=sorted(old,reverse=True)
    margin=sorted_old[0]-sorted_old[1]
    require(drift<=ABS_BOUND and scalar<=ABS_BOUND,"score drift exceeds public recovery envelope")
    require(margin>2*ABS_BOUND and winner(got)==winner(ref)==winner(old)==record["selected_index"],"unstable proposal rank")
    require(record["selected"]==GRAMMAR[record["selected_index"]] and record["random"]==GRAMMAR[record["random_index"]]
            and record["random_index"]!=record["selected_index"] and record["fixed"]==FIXED,"proposal config mismatch")
    return {"parameter_digest_exact":True,"score_bitwise_equal":got==old,
        "max_abs_torch_score_drift":drift,"max_abs_scalar_reference_drift":scalar,
        "absolute_bound":ABS_BOUND,"original_winner_margin":margin,"decision_parity":True,
        "original_selected_index":record["selected_index"],"recovered_selected_index":winner(got),
        "actual_617m":False,"scientific_acceptance":False}

def execute():
    root=Path(os.environ["RUNNER_TEMP"])/"vincent-pinned-public-recovery"
    doc=json.loads(RECEIPT.read_text())
    require(doc["source_sha"]==SOURCE and doc["run_id"]==ORIGINAL_RUN and doc["job_id"]==ORIGINAL_JOB
            and doc["original_workflow_conclusion"]=="failure","receipt identity")
    p=doc["receipt"]
    require(p["phase"]==2 and p["audit"]["memory_digest"]==MEMORY_PIN
            and stable_digest(p["memory"])==MEMORY_PIN,"pinned memory digest")
    m=ResearchMemory(root)
    require(not m.experiments and not m.strategy_updates,"destination nonempty")
    m.load_from_dict(p["memory"]);m._persist()
    m=ResearchMemory(root)
    require(m.digest()==MEMORY_PIN,"durable import mismatch")
    e=events(m)[-1]
    require(e["state"]=="claimed" and e["cycle"]==2,"terminal interruption expected")
    entry,rec=claim(m,2,e["hypothesis"],e["arms"])
    require(rec is not None,"missing terminal receipt")
    audit=reconcile_proposal(rec["neural_proposer"])
    before=m.costs["total_tokens_processed"]
    finalize(m,entry)
    require(m.costs["total_tokens_processed"]==before==TOTAL_CAP and m.costs["total_experiments_run"]==2
            and not m.positive_results() and len(m.negative_results())==2,"duplicate work or qualified public result")
    require(ResearchMemory(root).digest()==m.digest(),"final durable memory mismatch")
    print("FOUNDATION_RECOVERY_RECEIPT",json.dumps({"original_run":ORIGINAL_RUN,"original_conclusion":"failure",
        "original_memory_digest":MEMORY_PIN,"recovered_terminal_receipt":True,"rerun_optimizer_steps":0,
        "neural_replay":audit,"audit":m.export_audit_bundle(),"memory":m.to_dict()},sort_keys=True,allow_nan=False),flush=True)
