"""Bounded public-only adaptive primitive research probe over existing VRI memory.

A CI process claims one cycle, performs matched native Factory SGD/AdamW
learning and exact greedy evaluation, commits a receipt, exits; the next
process derives a distinct hypothesis from persisted DEVELOPMENT results.
No actual 617M model, acceptance panel, external teacher, deployment, or
indefinite scheduler. Only originally generated integer arithmetic.
"""
from dataclasses import replace
import json
import time
from pathlib import Path

import torch
from vincent.factory import ArchitectureCompiler, model_state_digest
from vincent.factory.contracts import ResourceBudget, assert_public_cpu_isolation, stable_digest, require
from vincent.factory.curriculum import CurriculumTask
from vincent.factory.orchestrator import TrainingConfig, UnifiedTrainingOrchestrator
from vincent.scientist.integrated_cycle import CompleteContextCodec
from vincent.scientist.clustered_stats import paired_question_cluster_inference
from vincent.factory.search import holm_bonferroni
from vincent.vri.memory import ResearchMemory
from vincent.vri.contracts import VRIBudget

SCHEMA = "vincent-primitive-lifecycle-public-v1"
SEEDS = (262911,262937)
WIDTH = 96
STEPS = 64
BATCH = 8
MAX_CYCLES = 2
TOTAL_CAP = MAX_CYCLES*2*len(SEEDS)*STEPS*BATCH*WIDTH
PARENT_EVIDENCE = "50297177175"
GEN = 32


def signed_problems():
    """Original labels, integer exact oracle; addition is canonicalized."""
    for op in ("+", "-"):
        for a in range(-9, 10):
            for b in range(-9, 10):
                if op == "+" and a > b:
                    continue
                yield op,a,b


def primitive_task(op,a,b,split,style="plain"):
    require(op in ("+","-") and style in ("plain","explicit"), "primitive family")
    if op=="+":
        a,b=sorted((a,b))
    exact=a+b if op=="+" else a-b
    prompt=(f"CALC ({a}){op}({b}) | ANSWER:" if style=="plain"
            else f"CALC {'ADD' if op=='+' else 'SUB'} A={a:+d} B={b:+d} | ANSWER:")
    semantic=stable_digest(["signed-primitive",op,a,b])
    return CurriculumTask(domain="arithmetic",split=split,seed=0,complexity=1,
        difficulty_score=.2,prompt=prompt,answer=str(exact),
        trace=f"S{'-' if exact<0 else '+'};M{abs(exact)}",
        problem_id=stable_digest([semantic,split,style]),semantic_id=semantic)


def composed_task(op,a,b,second,c,split,style="plain"):
    require(op in ("+","-") and second in ("+","-"),"composition operator")
    mid=a+b if op=="+" else a-b
    answer=mid+c if second=="+" else mid-c
    # Addition operands are already canonicalized in signed_problems.
    sid=stable_digest(["signed-composition",op,a,b,second,c])
    prompt=(f"CALC ({a}){op}({b}){second}({c}) | ANSWER:" if style=="plain"
            else f"CALC A={a:+d} {op}{b:+d} {second}{c:+d} | ANSWER:")
    return CurriculumTask(domain="arithmetic",split=split,seed=0,complexity=2,
        difficulty_score=.4,prompt=prompt,answer=str(answer),
        trace=f"I{mid}",problem_id=stable_digest([sid,split,style]),semantic_id=sid)


def partition(composed, wave):
    """Disjoint question IDs on both eval waves; no authority/acceptance claim."""
    rows=list(signed_problems())
    if composed:
        rows=[(op,a,b,second,c) for op,a,b in rows for second in ("+","-") for c in (-3,-1,1,3)]
    rows=sorted(rows,key=lambda x:stable_digest(["fixed-partition-v1",*x]))
    # Both waves own independent, disjoint evaluation IDs. Training may be shared
    # on primitive revisit, but no calibration or examination item enters it.
    train,dev1,dev2,check1,check2=rows[80:],rows[:20],rows[20:40],rows[40:60],rows[60:80]
    return train[:192],(dev1 if wave==1 else dev2),(check1 if wave==1 else check2)


def tasks(rows, split, style, composed):
    fn=composed_task if composed else primitive_task
    return [fn(*row,split,style) for row in rows]


class Codec(CompleteContextCodec):
    """Same fixed padded input position count in every arm."""
    def collate(self,tasks,*,max_seq_len=WIDTH,include_trace=False):
        x,y=super().collate(tasks,max_seq_len=max_seq_len,include_trace=include_trace)
        n=max_seq_len-x.shape[1]
        return torch.nn.functional.pad(x,(0,n),value=self.PAD_ID),torch.nn.functional.pad(y,(0,n),value=-100)


@torch.inference_mode()
def grade(model,panel,codec):
    correct=[]
    for t in panel:
        p=[codec.BOS_ID]+codec.encode_text(t.prompt.rstrip()+" ")
        require(len(p)+GEN<=model.max_seq_len,"generation context overflow")
        gen,_=model.generate_greedy(torch.tensor([p]),max_new_tokens=GEN,stop_token_id=codec.EOS_ID)
        v=gen[0].tolist()
        valid=bool(v) and v[-1]==codec.EOS_ID and all(32<=x<127 for x in v[:-1])
        correct.append(bool(valid and t.verify(codec.decode_ids(v))))
    return correct


def next_hypothesis(cycle, previous=None):
    if cycle==1:
        require(previous is None,"first cycle must not use future evidence")
        return {"hypothesis_id":"primitive-explicit-sign-v1","candidate":"explicit",
                "control":"plain","composed":False,"trace":False,
                "hypothesis":"Explicit operand signs improve elementary signed arithmetic generation.",
                "alternatives":["optimization insufficient","symbol representation does not generalize"],
                "basis":PARENT_EVIDENCE}
    require(cycle==2 and previous is not None,"next cycle needs completed evidence")
    # Selection sees only calibration, never the diagnostic fresh screen.
    if previous["development_accuracy"]["candidate"]>=.80:
        return {"hypothesis_id":"primitive-to-composition-v1","candidate":"explicit",
                "control":"plain","composed":True,"trace":False,
                "hypothesis":"After primitive mastery, explicit signed representation transfers to composition.",
                "alternatives":["composition increases decision depth","syntax advantage is superficial"],
                "basis":previous["fingerprint"]}
    return {"hypothesis_id":"primitive-sign-magnitude-credit-v1","candidate":"explicit",
            "control":"explicit","composed":False,"trace":True,
            "hypothesis":"Supervising compact sign and magnitude before the answer improves basic signed arithmetic.",
            "alternatives":["extra intermediate targets dilute answer credit","model capacity or learning budget insufficient"],
            "basis":previous["fingerprint"]}


def events(memory):
    return [e for e in memory.strategy_updates if e.get("schema")==SCHEMA]


def set_pause(memory, paused):
    history=events(memory)
    complete=[e for e in history if e["state"]=="complete"]
    # Controls apply between execution processes, not to an in-flight optimizer.
    require(len(complete)<MAX_CYCLES, "cycle budget exhausted")
    memory.record_strategy_update({"schema":SCHEMA,"state":"paused" if paused else "resumed",
                                   "cycle":len(complete)+1})


def claim(memory, cycle):
    """An interrupted uncertain claim remains held; never silently repeat work."""
    history=events(memory)
    controls=[e for e in history if e["state"] in ("paused","resumed")]
    require(not controls or controls[-1]["state"]!="paused","paused")
    complete=[e for e in history if e["state"]=="complete"]
    require(len(complete)+1==cycle and cycle<=MAX_CYCLES,"cycle duplicated or exhausted")
    prior=[e for e in history if e["cycle"]==cycle and e["state"]=="claimed"]
    if prior:
        fp=prior[-1]["fingerprint"]
        rec=memory.get_experiment(fp)
        require(rec is not None,"unreconciled interrupted claim; hold rather than duplicate execution")
        return prior[-1], rec
    previous=memory.get_experiment(complete[-1]["fingerprint"]) if complete else None
    h=next_hypothesis(cycle,previous)
    fp=stable_digest([SCHEMA,cycle,h,list(SEEDS),WIDTH,STEPS,BATCH])
    reserved=sum(e.get("reserved_positions",0) for e in history if e["state"]=="claimed")
    amount=2*len(SEEDS)*STEPS*BATCH*WIDTH
    require(amount<=VRIBudget().max_training_tokens,"existing VRI cycle token ceiling")
    require(reserved+amount<=TOTAL_CAP,"aggregate budget exceeded")
    require(not memory.has_experiment(fp),"duplicate fingerprint")
    claim_record={"schema":SCHEMA,"state":"claimed","cycle":cycle,"fingerprint":fp,
                  "hypothesis":h,"reserved_positions":amount}
    memory.record_hypothesis(h)
    memory.record_strategy_update(claim_record)
    return claim_record,None


def experiment(entry):
    begin=time.monotonic()
    h=entry["hypothesis"]; cycle=entry["cycle"]; composed=h["composed"]
    train,dev,check=partition(composed,cycle)
    codec=Codec(); compiler=ArchitectureCompiler()
    spec=replace(compiler.registry.get_template("vincent-factory-synthetic-tiny"),
                 name="public-signed-primitives",max_seq_len=WIDTH)
    budget=ResourceBudget(max_steps_per_candidate=STEPS,max_training_tokens=STEPS*BATCH*WIDTH,
                          max_wall_seconds=90,max_ram_mib=2048)
    rows={"candidate":[],"control":[],"parent":[]}; dev_rows={"candidate":[],"control":[]}
    receipt_arms={"candidate":[],"control":[]}
    total=0; peak=0
    for seed in SEEDS:
        parent,_=compiler.compile(spec,seed=seed); pin=model_state_digest(parent)
        parent_panel=tasks(check,"heldout",h["control"],composed)
        rows["parent"].append(grade(parent,parent_panel,codec))
        for role in ("candidate","control"):
            style=h[role]
            training=tasks(train,"train",style,composed)
            calib=tasks(dev,"calibration",style,composed)
            fresh=tasks(check,"heldout",style,composed)
            require(len({t.semantic_id for t in training+calib+fresh})==len(training+calib+fresh),"data overlap")
            include_trace=h["trace"] and role=="candidate"
            for t in training+calib+fresh:
                ids,labels=codec.encode_task(t,max_seq_len=WIDTH,include_trace=include_trace)
                require(sum(v!=-100 for v in labels)<=GEN,"supervised target exceeds generation limit")
                require(1+len(codec.encode_text(t.prompt.rstrip()+" "))+GEN<=WIDTH,"generation context overflow")
            config=TrainingConfig(seed=seed,steps=STEPS,batch_size=BATCH,include_trace=include_trace)
            learner=UnifiedTrainingOrchestrator(budget=budget,codec=codec)
            model,r=learner.train_candidate(parent,training,config)
            require(r.steps_completed==STEPS and r.tokens_processed==STEPS*BATCH*WIDTH,
                    "unmatched training work")
            require(model_state_digest(parent)==pin and model_state_digest(model)==r.final_state_digest,
                    "broken parent or candidate state digest")
            total+=r.tokens_processed; peak=max(peak,r.peak_rss_bytes)
            dev_rows[role].append(grade(model,calib,codec))
            rows[role].append(grade(model,fresh,codec))
            receipt_arms[role].append(r.to_dict())
            require(time.monotonic()-begin<180,"aggregate wall limit")
    require(total==entry["reserved_positions"],"reserved work mismatch")
    mean=lambda m: {k:sum(map(sum,v))/(len(SEEDS)*len(v[0])) for k,v in m.items()}
    dev_accuracy=mean(dev_rows); screen_accuracy=mean(rows)
    comp={k:paired_question_cluster_inference(rows[k],rows["candidate"]).to_dict() for k in ("parent","control")}
    for x,p in zip(comp.values(),holm_bonferroni([x["two_sided_signflip_p"] for x in comp.values()])):
        x["holm_p"]=p
    return {"fingerprint":entry["fingerprint"],"invention_id":h["hypothesis_id"],
        "invention_name":h["hypothesis_id"],"hypothesis_id":h["hypothesis_id"],
        "target_domain":"arithmetic","mechanism_family":"primitive_supervision",
        "qualified_for_review":False,"rejection_reasons":["public_development_only"],
        "accuracy_gain":screen_accuracy["candidate"]-screen_accuracy["control"],
        "holm_adjusted_p":comp["control"]["holm_p"],"retention_delta":0.,
        "retention_measured":False, "wall_seconds":round(time.monotonic()-begin,5),
        "tokens_processed":total,"peak_rss_bytes":peak, "seeds":list(SEEDS),
        "distinct_development_questions":len(dev),"distinct_fresh_questions":len(check),
        "train_semantic_digest":stable_digest([t.semantic_id for t in tasks(train,"train","plain",composed)]),
        "development_semantic_digest":stable_digest([t.semantic_id for t in tasks(dev,"calibration","plain",composed)]),
        "fresh_semantic_digest":stable_digest([t.semantic_id for t in tasks(check,"heldout","plain",composed)]),
        "development_accuracy":dev_accuracy,"fresh_screen_accuracy":screen_accuracy,
        "comparisons":comp,"arms":receipt_arms,"parent_immutable_verified":True,
        "actual_617m_training":False,"external_llm_api_used":False,"auto_promoted":False}


def execute(root,cycle):
    isolation=assert_public_cpu_isolation()
    require(torch.get_num_threads()<=2,"CPU thread limit")
    torch.use_deterministic_algorithms(True)
    memory=ResearchMemory(root)
    entry,recovered=claim(memory,cycle)
    if recovered is None:
        result=experiment(entry)
        memory.record_experiment(fingerprint=entry["fingerprint"],experiment_record=result)
    else:
        result=recovered
    memory.record_strategy_update({"schema":SCHEMA,"state":"complete","cycle":cycle,
        "fingerprint":entry["fingerprint"],"next_cycle":cycle+1 if cycle<MAX_CYCLES else None})
    audit=memory.export_audit_bundle()
    print("PRIMITIVE_LIFECYCLE_RECEIPT",json.dumps({"cycle":cycle,"hypothesis":entry["hypothesis"],
        "recovered_terminal_receipt":recovered is not None,"result":result,"audit":audit,
        "isolation":isolation},sort_keys=True,allow_nan=False),flush=True)

