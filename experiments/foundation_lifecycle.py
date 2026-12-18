"""Bounded three-job public VRI lifecycle; no indefinite scheduler.

Cross-runner job outputs contain ONLY small public procedural experiment
receipts and learned surrogate parameters, with run/source/digest binding.
No Actions artifact, private data, or write credential. Failed/uncertain claims
are held; a terminal receipt from an interrupted finalize can be reconciled.
"""
import base64
import json
import os
import zlib
from pathlib import Path

from vincent.factory.contracts import require,stable_digest
from vincent.vri.memory import ResearchMemory
from vincent.vri.neural_outcome import fit,verify_proposal
from experiments.foundation_learning import run_arms,ARMS,SEEDS,POS_PER_ARM

SCHEMA="vincent-foundation-neural-research-v1"
TOTAL_CAP=(4+3)*len(SEEDS)*POS_PER_ARM
LIMIT=256*1024
WIRE_LIMIT=48*1024

def events(m):
    return [e for e in m.strategy_updates if e.get("schema")==SCHEMA]

def claim(m,cycle,hypothesis,arms):
    es=events(m)
    finished=[e for e in es if e["state"]=="complete"]
    require(cycle==len(finished)+1 and cycle in (1,2),"duplicate or exhausted lifecycle")
    prior=[e for e in es if e["cycle"]==cycle and e["state"]=="claimed"]
    fp=stable_digest([SCHEMA,cycle,hypothesis,arms,list(SEEDS),POS_PER_ARM])
    if prior:
        require(prior[-1]["fingerprint"]==fp,"changed pending experiment")
        rec=m.get_experiment(fp)
        require(rec is not None,"uncertain interrupted claim; no automatic rerun")
        return prior[-1],rec
    reserved=len(arms)*len(SEEDS)*POS_PER_ARM
    require(reserved<=200_000 and reserved+sum(e.get("reserved",0) for e in es)<=TOTAL_CAP,"cycle or aggregate budget")
    require(not m.has_experiment(fp),"duplicate experiment")
    event={"schema":SCHEMA,"state":"claimed","cycle":cycle,"fingerprint":fp,"reserved":reserved,
           "hypothesis":hypothesis,"arms":arms}
    m.record_hypothesis({"hypothesis_id":fp,**hypothesis})
    m.record_strategy_update(event)
    return event,None

def record(m,entry,result,proposer=None):
    require(result["positions"]==entry["reserved"],"receipt work mismatch")
    rec={"fingerprint":entry["fingerprint"],"hypothesis_id":entry["fingerprint"],
         "invention_id":entry["fingerprint"],"invention_name":entry["hypothesis"]["claim"],
         "target_domain":"arithmetic","mechanism_family":"neural_foundational_research",
         "qualified_for_review":False,"rejection_reasons":["public_development_only"],
         "retention_delta":0.,"retention_measured":False,"tokens_processed":result["positions"],
         "wall_seconds":result["wall_seconds"],"peak_rss_bytes":result["peak_rss_bytes"],
         "result":result,"neural_proposer":proposer}
    m.record_experiment(fingerprint=entry["fingerprint"],experiment_record=rec)
    return rec

def finalize(m,entry):
    require(m.has_experiment(entry["fingerprint"]),"receipt absent")
    require(not any(e["state"]=="complete" and e["cycle"]==entry["cycle"] for e in events(m)),"already finalized")
    rec=m.get_experiment(entry["fingerprint"])
    require(rec["tokens_processed"]==entry["reserved"],"reservation mismatch")
    m.record_strategy_update({"schema":SCHEMA,"state":"complete","cycle":entry["cycle"],"fingerprint":entry["fingerprint"]})

def encode_state(m,phase,source,run):
    payload={"schema":SCHEMA,"phase":phase,"source":source,"run":run,"memory":m.to_dict(),"digest":m.digest()}
    raw=json.dumps(payload,allow_nan=False,sort_keys=True,separators=(",",":")).encode()
    wire=base64.b64encode(zlib.compress(raw,9)).decode("ascii")
    require(len(raw)<=LIMIT and len(wire)<=WIRE_LIMIT,"public handoff bound")
    return wire,stable_digest(payload)

def recover(root,wire,digest,phase,source,run):
    require(0<len(wire)<=WIRE_LIMIT,"wire bound")
    decomp=zlib.decompressobj()
    raw=decomp.decompress(base64.b64decode(wire,validate=True),LIMIT+1)
    require(len(raw)<=LIMIT and decomp.eof and not decomp.unconsumed_tail and not decomp.unused_data,"snapshot integrity/bound")
    payload=json.loads(raw)
    require(stable_digest(payload)==digest and payload["schema"]==SCHEMA and payload["phase"]==phase
            and payload["source"]==source and payload["run"]==run,"snapshot binding")
    require(stable_digest(payload["memory"])==payload["digest"],"memory digest")
    m=ResearchMemory(root)
    require(not m.hypotheses and not m.experiments and not m.strategy_updates,"nonempty destination")
    m.load_from_dict(payload["memory"])
    m._persist()
    require(ResearchMemory(root).digest()==payload["digest"],"recovered state storage")
    return m

def emit(m,phase,source,run):
    wire,digest=encode_state(m,phase,source,run)
    with open(os.environ["GITHUB_OUTPUT"],"a",encoding="utf-8") as f:
        f.write("snapshot="+wire+"\ndigest="+digest+"\n")
    print("FOUNDATION_MEMORY_RECEIPT",json.dumps({"phase":phase,"digest":digest,
          "audit":m.export_audit_bundle(),"memory":m.to_dict()},sort_keys=True,allow_nan=False),flush=True)

def execute(phase):
    import torch
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    root=Path(os.environ["RUNNER_TEMP"])/"vincent-foundation-vri"
    source=os.environ["GITHUB_SHA"];run=os.environ["GITHUB_RUN_ID"]+":"+os.environ["GITHUB_RUN_ATTEMPT"]
    if phase==1:
        m=ResearchMemory(root)
        h={"claim":"Isolate single-digit arithmetic memorization and transfer under matched optimization, token format and curriculum.",
           "basis":"50298937367","scope":"public_foundation"}
        entry,rec=claim(m,1,h,ARMS)
        require(rec is None,"unexpected first cycle receipt")
        result=run_arms("+",ARMS,"compact")
        record(m,entry,result)
        finalize(m,entry)
    elif phase==2:
        m=recover(root,os.environ["PRIOR_SNAPSHOT"],os.environ["PRIOR_DIGEST"],1,source,run)
        e=events(m)[-1]
        require(e["state"]=="complete","cycle one incomplete")
        p=fit(m.get_experiment(e["fingerprint"])["result"])
        require(verify_proposal(p),"neural checkpoint")
        arms={"neural":p["selected"],"fixed":p["fixed"],"random":p["random"]}
        h={"claim":"Learned correction from real primitive learning curves proposes a new bounded treatment on a distinct single-digit operation.",
           "basis":e["fingerprint"],"proposal_digest":p["state_digest"],
           "selection":"neural_score_argmax","scope":"public_foundation"}
        entry,rec=claim(m,2,h,arms)
        require(rec is None,"unexpected existing second receipt")
        result=run_arms("-",arms,"fixed")
        record(m,entry,result,p)
        # Deliberate interruption boundary AFTER terminal receipt, BEFORE
        # finalize. The next independent runner must reconcile, not retrain.
    else:
        require(phase==3,"bounded lifecycle phase")
        m=recover(root,os.environ["PRIOR_SNAPSHOT"],os.environ["PRIOR_DIGEST"],2,source,run)
        e=events(m)[-1]
        require(e["state"]=="claimed" and e["cycle"]==2,"expected interrupted terminal receipt")
        entry,rec=claim(m,2,e["hypothesis"],e["arms"])
        require(rec is not None and verify_proposal(rec["neural_proposer"]),"resume receipt or neural state")
        before=m.costs["total_tokens_processed"]
        finalize(m,entry)
        require(m.costs["total_tokens_processed"]==before==TOTAL_CAP,"duplicate work or budget mismatch")
        require(m.costs["total_experiments_run"]==2 and len(m.negative_results())==2
                and not m.positive_results(),"public qualification boundary")
        require(events(m)[-1]["state"]=="complete","final reconciliation")
    emit(m,phase,source,run)
