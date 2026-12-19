"""Paired V3/V7 research evaluation; no training or external inference.

Legacy arithmetic panels are regression tests. New paraphrased arithmetic
probes were created after V7's immutable checkpoint; they are developer-authored
diagnostics, not independent external acceptance. All generated replies remain
private. Never unlock general training solely from this report.
"""
from __future__ import annotations
import hashlib
import json
import math
import random
from collections import defaultdict
from decimal import Decimal
from fractions import Fraction
from pathlib import Path

import torch

from .arithmetic_continuation import curriculum
from .structured_arithmetic import make_curriculum
from .build_trading_corpus import normalized, digest
from .vincent_native.generated_references import round_4
from .vincent_native.pilot_acceptance import numeric_answer, sha
from .vincent_native.training_and_datasets import select_pilot_rows, _collate_batch

V3_MANIFEST = "94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a"
V7_MANIFEST = "d9c0a85919330e0f1034579e5b22bfc9c6c89c0fc5f551d6fb022965e617b8fd"
FAMILIES = ("add","subtract","multiply","divide","margin","pnl","funding","risk","scanner")

def canonical_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def fresh_tasks(seed=261217, per_family=8):
    if not 1 <= per_family <= 32: raise ValueError("Diagnostic bound")
    rng=random.Random(seed);result=[]
    for family in FAMILIES:
        for i in range(per_family):
            a,b=rng.sample(range(31,97),2)
            if family=="add": p=f"Combine {a} with {b}. What is their total?"; y=a+b
            elif family=="subtract": p=f"Take {a} away from {b}. What remains?"; y=b-a
            elif family=="multiply": p=f"There are {b} equal groups, each containing {a} units. How many units altogether?"; y=a*b
            elif family=="divide": p=f"Split {a} equally among {b} groups. How many units per group?"; y=Fraction(a,b)
            elif family=="margin": p=f"For a hypothetical position, leverage is {b}x and notional is {a*100} USDT. Ignoring fees, find initial margin in USDT."; y=Fraction(a*100,b)
            elif family=="pnl": p=f"Fees are {a} USDT and gross profit is {b} USDT in a paper trade. What is net profit in USDT?"; y=b-a
            elif family=="funding": p=f"A fictional contract pays {a} USDT each period for {b} periods. Find the total payment in USDT."; y=a*b
            elif family=="risk": p=f"A fictional portfolio lost {a} USDT from a peak of {b*10} USDT. What percentage drawdown is this?"; y=Fraction(100*a,b*10)
            elif family=="scanner":
                # Balanced true/false plus equality boundaries.
                a,b=(a,a) if i%4==0 else (min(a,b),max(a,b)) if i%4 in (1,2) else (max(a,b),min(a,b))
                p=f"The threshold is {a} and observed volume is {b}. A toy rule passes only when volume exceeds threshold, not on equality. Output 1 for pass, 0 otherwise."; y=int(b>a)
            p+=" Round if needed to four decimal places. Give only the final ANSWER: line."
            result.append(dict(id="v7-fresh:"+hashlib.sha256(p.encode()).hexdigest(),panel="post_checkpoint_paraphrases",family=family,prompt=p,expected=round_4(y)))
    if len({x["id"] for x in result})!=len(result):raise ValueError("Duplicate generated diagnostic")
    return result

def build_panels(registered_train,registered_val):
    old_train,old_eval,_=curriculum()
    structured_train,structured_eval=make_curriculum()
    def prompt(row):return row["messages"][0]["content"]
    def convert(row,panel):
        return dict(id=row["id"],panel=panel,family=row["provenance"]["family"],prompt=prompt(row),expected=row["provenance"]["exact_answer"])
    tasks=[convert(r,"legacy_32") for r in old_eval]+[convert(r,"structured_72") for r in structured_eval]+fresh_tasks()
    train_keys={digest(normalized(prompt(r))) for r in [*registered_train,*old_train,*structured_train]}
    known_keys=train_keys|{digest(normalized(prompt(r))) for r in [*registered_val,*old_eval,*structured_eval]}
    ids=set();keys=set()
    for t in tasks:
        key=digest(normalized(t["prompt"]))
        if t["id"] in ids or key in keys or key in train_keys or (t["panel"]=="post_checkpoint_paraphrases" and key in known_keys):
            raise ValueError("Evaluation exact prompt overlap: "+t["id"])
        ids.add(t["id"]);keys.add(key)
    return tasks,dict(exact_prompt_overlap=0,task_sha256=canonical_hash(tasks),training_prompt_keys_checked=len(train_keys),fresh_external_acceptance=False)

def verified_checkpoint(root,expected,*,hash_many=None):
    root=Path(root)
    marker=json.loads((root/"VINCent_COMPLETE.json").read_text())
    if marker.get("status")!="PRIVATE_CHECKPOINT_READBACK_VERIFIED" or marker.get("manifest_sha256")!=expected or sha(root/"provenance_manifest.json")!=expected:
        raise ValueError("Checkpoint identity mismatch")
    m=json.loads((root/"provenance_manifest.json").read_text())
    files={**m["shard_sha256"],"config.json":m["config_sha256"],"model.safetensors.index.json":m["index_sha256"],"tokenizer.json":m["tokenizer_file_sha256"],"provenance_manifest.json":expected}
    if marker.get("files")!=files or marker.get("public_distribution") is not False:
        raise ValueError("Checkpoint marker coverage mismatch")
    total=0
    paths=[]
    for name,h in files.items():
        p=root/name
        if Path(name).name!=name or p.is_symlink() or not p.is_file():raise ValueError("Invalid checkpoint member")
        total+=p.stat().st_size
        if total>1024**3:raise ValueError("Checkpoint readback mismatch")
        paths.append(p)
    if marker.get("bytes")!=total:raise ValueError("Checkpoint byte count mismatch")
    actual=[sha(p) for p in paths] if hash_many is None else hash_many(paths)
    if list(actual)!=list(files.values()):raise ValueError("Checkpoint readback mismatch")
    return m

@torch.inference_mode()
def batch_greedy(model,tok,prompts,*,max_new_tokens=64,batch_size=4,progress_check=None):
    """Right-pad only future positions; gather each row's own causal position.
    No truncated prompt or extra tokens beyond its context budget. Verify
    against the original unbatched generate on representative real prompts.
    """
    if not 1<=batch_size<=8 or not 1<=max_new_tokens<=128:raise ValueError("Generation bounds")
    model.eval();dev=next(model.parameters()).device
    stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    encoded=[tok.encode(tok.render_chat([{"role":"user","content":p}],add_generation_prompt=True)) for p in prompts]
    if any(not ids or len(ids)+max_new_tokens>model.max_seq_len for ids in encoded):
        raise ValueError("Evaluation prompt exceeds untruncated context")
    result=[None]*len(prompts)
    # Length sorting reduces padding while preserving canonical output order.
    order=sorted(range(len(prompts)),key=lambda i:(len(encoded[i]),i))
    for start in range(0,len(order),batch_size):
        indexes=order[start:start+batch_size]; sequences=[list(encoded[i]) for i in indexes]
        outputs=[[] for _ in indexes];done=[False]*len(indexes)
        for _ in range(max_new_tokens):
            if progress_check is not None:progress_check()
            width=max(map(len,sequences))
            cur=torch.full((len(indexes),width),tok.pad_token_id,dtype=torch.long,device=dev)
            for i,row in enumerate(sequences):cur[i,:len(row)]=torch.tensor(row,dtype=torch.long,device=dev)
            positions=torch.tensor([len(r)-1 for r in sequences],device=dev)
            logits=model(cur)["logits"][torch.arange(len(indexes),device=dev),positions,:]
            if not torch.isfinite(logits).all():raise ValueError("Nonfinite generation")
            ids=logits.argmax(-1).tolist()
            for i,n in enumerate(ids):
                if not done[i]:
                    outputs[i].append(n);sequences[i].append(n)
                    done[i]=n in stop
            if all(done):break
        for i,idx in enumerate(indexes):
            result[idx]={"generated_ids":outputs[i],"generated_text":tok.decode(outputs[i],skip_special_tokens=True)}
    return result

def verified_generation(model,tok,tasks,batch_size=4):
    prompts=[t["prompt"] for t in tasks]
    out=batch_greedy(model,tok,prompts,batch_size=batch_size)
    sample=[]
    for panel in sorted({t["panel"] for t in tasks}):
        inds=[i for i,t in enumerate(tasks) if t["panel"]==panel]
        sample.extend([inds[0],inds[-1]])
    for i in sorted(set(sample)):
        one=model.generate(tok,prompts[i],max_new_tokens=64,temperature=0.0)
        if one["generated_ids"]!=out[i]["generated_ids"]:
            raise ValueError("Batched greedy parity mismatch: "+tasks[i]["id"])
    return out,len(set(sample))

def score_pairs(tasks,base_outputs,candidate_outputs):
    if not tasks or len(tasks)!=len(base_outputs) or len(tasks)!=len(candidate_outputs) or len({t["id"] for t in tasks})!=len(tasks):
        raise ValueError("Incomplete or duplicate paired panel")
    details=[]
    for t,b,c in zip(tasks,base_outputs,candidate_outputs):
        expected=Decimal(t["expected"])
        a=numeric_answer(b["generated_text"]);z=numeric_answer(c["generated_text"])
        details.append(dict(id=t["id"],panel=t["panel"],family=t["family"],expected=t["expected"],
          baseline_correct=a==expected,candidate_correct=z==expected,baseline_parsed=a is not None,candidate_parsed=z is not None,
          baseline_answer=None if a is None else str(a),candidate_answer=None if z is None else str(z),
          baseline_reply_sha256=canonical_hash(b["generated_ids"]),candidate_reply_sha256=canonical_hash(c["generated_ids"])))
    def counts(rows):
        n=len(rows);wins=sum(not x["baseline_correct"] and x["candidate_correct"] for x in rows)
        losses=sum(x["baseline_correct"] and not x["candidate_correct"] for x in rows);d=wins+losses
        p=min(1.0,2*sum(math.comb(d,k) for k in range(min(wins,losses)+1))/2**d) if d else 1.0
        return dict(tested=n,baseline_correct=sum(x["baseline_correct"] for x in rows),candidate_correct=sum(x["candidate_correct"] for x in rows),baseline_parsed=sum(x["baseline_parsed"] for x in rows),candidate_parsed=sum(x["candidate_parsed"] for x in rows),wins=wins,regressions=losses,mcnemar_exact_p=p)
    panels={p:counts([x for x in details if x["panel"]==p]) for p in sorted({x["panel"] for x in details})}
    family={f:counts([x for x in details if x["family"]==f]) for f in sorted({x["family"] for x in details})}
    overall=counts(details)
    return dict(overall=overall,panels=panels,families=family,details=details,
        non_regression=overall["regressions"]==0,quality_acceptance=False,fresh_external_acceptance=False,promotion_allowed=False,general_phase_locked=True)

def additional_validation(tok,rows,max_length=512):
    # Exclude the exact subset used by the V7 joint pilot; these are still
    # previously registered validation rows, not independent frozen tests.
    previous,_=select_pilot_rows(tok,rows,max_length=max_length,per_kind=32,seed=261214)
    excluded={x["row_id"] for x in previous}
    more=[];coverage={}
    for kind in sorted({r["provenance"]["source_kind"] for r in rows}):
        remaining=[r for r in rows if r["id"] not in excluded and r["provenance"]["source_kind"]==kind]
        if not remaining:
            coverage[kind]={"available":0,"selected":0};continue
        try:
            selected,counts=select_pilot_rows(tok,remaining,max_length=max_length,per_kind=32,seed=261217)
        except ValueError as exc:
            if str(exc)!="No encodable examples for registered source kind: "+kind:raise
            coverage[kind]={"available":len(remaining),"selected":0,"too_long_in_scanned":len(remaining)};continue
        more.extend(selected);coverage.update(counts)
    if not more or excluded&{r["row_id"] for r in more}:raise ValueError("Empty or overlapping validation")
    return more,coverage

@torch.inference_mode()
def validation_ce(model,tok,rows):
    model.eval();device=next(model.parameters()).device
    total=0.;n=0
    for start in range(0,len(rows),2):
        x,y=(a.to(device) for a in _collate_batch(rows[start:start+2],tok.pad_token_id))
        count=int((y[:,1:]!=-100).sum())
        v=float(model(x,labels=y)["ce_loss"])
        if count<1 or not math.isfinite(v):raise ValueError("Invalid CE")
        total+=count*v;n+=count
    if n==0:raise ValueError("Empty validation")
    return dict(ce=total/n,supervised_tokens=n,rows=len(rows))
