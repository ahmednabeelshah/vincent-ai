"""V8: bounded disjoint source rows and joint replay from actual private V7.

A new slice is genuine source weight coverage, not a complete native layer.
The 9 peers not expanded in this wave remain active; no source is excluded.
"""
from __future__ import annotations
import hashlib,json,math,random,struct
from collections import Counter,defaultdict
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
from pathlib import Path

import numpy as np
import torch
from .all_peer_expansion import retained,index_inventory,decode_ue8m0_fp8,V41_REPO,V41_CONFIG_SHA
from .compatibility_probe import HEADER_CAP,parse_header
from .phase1_preflight import BoundedRange
from .source_review import get
from .vincent_native.rights_and_sources import _decode_safetensors_raw
from .vincent_native.generated_references import round_4
from .vincent_native.training_and_datasets import select_pilot_rows,_collate_batch
from .paired_checkpoint_eval import build_panels
from .build_trading_corpus import digest,normalized

ROOT=Path(__file__).resolve().parent
CAP=8*1024**2
WAVE_COUNT=18
FAMILIES=("add","subtract","multiply","divide","margin","pnl","funding","risk","scanner")
def sha(x):return hashlib.sha256(x).hexdigest()

def next_window(m,start,n,alignment=1):
    if type(m)!=int or type(start)!=int or type(n)!=int or n<=0 or start<0 or start+n>m or alignment<=0 or start%alignment or n%alignment:
        raise ValueError("Bad previous row window")
    if start+n+n<=m:return start+n,n
    if start>=n:return start-n,n
    return None

def wave_plan(receipt):
    if receipt.get("run_id")!=49184897485 or receipt.get("conclusion")!="success":raise ValueError("Wrong source evidence")
    p=receipt["report"]
    if p["peers"]!=27 or p["blocks_verified"]!=29 or len(p["source_evidence"])!=29:raise ValueError("Prior scope drift")
    todo=[];held=[]
    for e in p["source_evidence"]:
        if e["kind"]!="linear_projection_slice":
            held.append((e["repo"],"expert_core_retained"));continue
        align=32 if e["repo"]==V41_REPO else 1
        win=next_window(e["source_shape"][0],e["row_start"],e["row_count"],align)
        if win is None:
            held.append((e["repo"],"no_full_disjoint_window_in_existing_operator"));continue
        todo.append({**e,"next_start":win[0],"next_count":win[1]})
    if len(todo)!=WAVE_COUNT or len({e["repo"] for e in todo})!=WAVE_COUNT:raise ValueError("Wave plan drift")
    return todo,sorted(set(held))

def acquire_one(e,row):
    if row["repo"]!=e["repo"] or row["revision"]!=e["revision"]:raise ValueError("Revision drift")
    audit={r["repo"]:r for r in json.loads((ROOT/"all_candidate_audit_receipt_2026-12-13.json").read_text())["models"]}
    item=index_inventory(row,audit[e["repo"]].get("index"))
    if item["index_sha256"]!=e["index_sha256"] or item["index"][e["slot"]]!=e["shard"]:raise ValueError("Pinned index drift")
    sizes={x["name"]:x["bytes"] for x in item["shards"]};cache={}
    def read_header(slot,shard,expected):
        if item["index"][slot]!=shard:raise ValueError("Shard identity drift")
        if shard not in cache:
            reader=BoundedRange(item["url"](shard),sizes[shard],cap=8+HEADER_CAP+CAP)
            length=struct.unpack("<Q",reader.read(8))[0]
            if not 0<length<=HEADER_CAP:raise ValueError("Header bound")
            raw=reader.read(length)
            cache[shard]=(reader,length,parse_header(raw,sizes[shard]),sha(raw))
        rd,h,entries,hsh=cache[shard]
        if hsh!=expected:raise ValueError("Pinned header drift")
        return rd,h,entries[slot]
    rd,h,w=read_header(e["slot"],e["shard"],e["header_sha256"])
    if w["shape"]!=e["source_shape"]:raise ValueError("Source shape drift")
    m,width=w["shape"];start,n=e["next_start"],e["next_count"];a,b=w["data_offsets"]
    if not (start+n<=e["row_start"] or start>=e["row_start"]+e["row_count"]):raise ValueError("Overlapping source window")
    hashes={};extra={};extra_bytes=0
    fmt=e["quant_format"]
    if fmt in ("BF16","F16","F32"):
        unit=4 if fmt=="F32" else 2
        if w["dtype"]!=fmt or b-a!=m*width*unit or n*width*unit>CAP:raise ValueError("Plain matrix schema")
        rd.seek(8+h+a+start*width*unit);raw=rd.read(n*width*unit)
        z=_decode_safetensors_raw(raw,fmt,[n,width])
    elif e["repo"]==V41_REPO and fmt=="FP8_E4M3_UE8M0_BLOCK32_REFERENCE_DECODED":
        cfg=get(item["url"]("config.json"),cap=2*1024**2)
        if sha(cfg)!=V41_CONFIG_SHA or w["dtype"]!="F8_E4M3" or b-a!=m*width or start%32 or n%32:raise ValueError("FP8 schema drift")
        rd.seek(8+h+a+start*width);raw=rd.read(n*width)
        sr,sl,se=read_header(e["scale_slot"],e["scale_shard"],e["scale_header_sha256"])
        sw=(width+31)//32
        if se["shape"]!=[(m+31)//32,sw] or se["dtype"] not in ("U8","F8_E8M0","F8_E8M0FNU") or se["data_offsets"][1]-se["data_offsets"][0]!=math.prod(se["shape"]):raise ValueError("Scale schema drift")
        sr.seek(8+sl+se["data_offsets"][0]+start//32*sw);scale=sr.read(n//32*sw)
        z=decode_ue8m0_fp8(raw,(n,width),scale,(n//32,sw))
        hashes[f'rows:{e["scale_slot"]}:{start//32}:{n//32}']=sha(scale)
        extra=dict(scale_slot=e["scale_slot"],scale_sha256=sha(scale),scale_row_start=start//32,scale_row_count=n//32)
        extra_bytes=len(scale)
    else:raise ValueError("Unsupported prior format")
    if sha(raw)==e["sha256"] or not torch.isfinite(z).all() or not torch.count_nonzero(z):raise ValueError("Duplicate or invalid new weight")
    block=f'rows:{e["slot"]}:{start}:{n}';hashes[block]=sha(raw)
    spec=dict(repo=e["repo"],revision=e["revision"],kind="linear_projection_slice",block_id=block,in_dim=width,mid_dim=n,out_dim=n,source_hashes=hashes,
        quant_format=fmt,rights_category="OWNER_RETAINED_RESEARCH_INVENTORY",source_slot=e["slot"],source_shape=e["source_shape"],row_start=start,row_count=n,projection_scope="source_linear_rows_not_full_layer")
    proof=dict(repo=e["repo"],revision=e["revision"],block_id=block,slot=e["slot"],shard=e["shard"],old_start=e["row_start"],old_count=e["row_count"],row_start=start,row_count=n,sha256=sha(raw),prior_sha256=e["sha256"],header_sha256=e["header_sha256"],index_sha256=e["index_sha256"],source_bytes=len(raw)+extra_bytes,range_bytes=sum(v[0].transferred for v in cache.values()),decoded_elements=z.numel(),**extra)
    return spec,{"weight":z},proof

def acquire_wave(parent,receipt):
    todo,held=wave_plan(receipt);rows=retained()
    if set(parent.peer_ids)!=set(rows) or len(parent.peer_ids)!=27:raise ValueError("Parent peers")
    prior=parent.config["peer_expansion"]
    if sum(map(len,prior.values()))!=29:raise ValueError("Parent block count")
    for e in todo:
        key=f'rows:{e["slot"]}:{e["row_start"]}:{e["row_count"]}'
        match=[s for s in prior[e["repo"]] if s["block_id"]==key and s["source_hashes"].get(key)==e["sha256"]]
        if len(match)!=1:raise ValueError("V7 source identity mismatch")
    specs={};weights={};proof=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for s,w,p in pool.map(lambda e:acquire_one(e,rows[e["repo"]]),todo):
            specs[s["repo"]]=[s];weights[(s["repo"],s["block_id"])]=w;proof.append(p)
    if len(specs)!=WAVE_COUNT:raise ValueError("Incomplete wave")
    return specs,weights,proof,held

def training_rows(seed=261218):
    """New generated train-only examples, separate from all previous panels.
    48 per arithmetic/finance family and 128 balanced scanner examples.
    """
    r=random.Random(seed);out=[]
    for family in FAMILIES:
        count=128 if family=="scanner" else 48
        for i in range(count):
            a,b=r.sample(range(101,999),2)
            if family=="add":p=f"Add {a} and {b}.";y=a+b
            elif family=="subtract":p=f"Subtract {a} from {b}.";y=b-a
            elif family=="multiply":p=f"Find the product of {a} and {b}.";y=a*b
            elif family=="divide":p=f"Divide {a} by {b}.";y=Fraction(a,b)
            elif family=="margin":p=f"A hypothetical contract has notional {a*100} USDT and leverage {b}x. Find collateral required, ignoring fees.";y=Fraction(a*100,b)
            elif family=="pnl":p=f"A fictional trade has gross profit {a} USDT and fees {b} USDT. Calculate net profit.";y=a-b
            elif family=="funding":p=f"A fictional position pays {a} USDT in funding for each of {b} periods. Calculate total funding.";y=a*b
            elif family=="risk":p=f"A portfolio falls by {a} USDT from {b*100} USDT. Calculate percentage drawdown.";y=Fraction(a,b)
            elif family=="scanner":
                if i<64:
                    if i%4==0:a=b=101+i
                    elif i%4 in (1,2):a,b=min(a,b),max(a,b)
                    else:a,b=max(a,b),min(a,b)
                    p=f"Toy scanner: volume {b}, threshold {a}. Strict rule is volume greater than threshold. Return 1 if passes, otherwise 0.";y=int(b>a)
                else:
                    a,b=min(a,b),max(a,b)
                    price=b+1+i if i%4 in (1,2) else b
                    if i%4==3:a=b+1;price=b+1+i
                    p=f"Toy scanner: threshold {a}, final volume {b}, price metric {price}. Accept only if volume is at least threshold AND price metric is strictly greater than volume. Return 1 if passes, otherwise 0.";y=int(b>=a and price>b)
            p+=" Round to four decimal places if needed. Give only the final ANSWER: line."
            out.append(dict(id="v8-train:"+sha(p.encode()),messages=[dict(role="user",content=p),dict(role="assistant",content="ANSWER: "+round_4(y))],provenance=dict(split="train",source_kind="generated_reference",family=family,exact_answer=round_4(y))))
    if len(out)!=512 or len({x["id"] for x in out})!=512:raise ValueError("Generated identity collision")
    return out

def prepare_replay(tok,registered,val):
    tasks,_=build_panels(registered,val)
    blocked={digest(normalized(t["prompt"])) for t in tasks}
    gen=training_rows()
    new={digest(normalized(x["messages"][0]["content"])) for x in gen}
    existing={digest(normalized(x["messages"][0]["content"])) for x in registered+val}
    if new&(blocked|existing) or len(new)!=512:raise ValueError("Training/evaluation overlap")
    old,_=select_pilot_rows(tok,registered,max_length=512,per_kind=256,seed=261213)
    previous={r["row_id"] for r in old[:256]}
    eligible=[r for r in registered if r["id"] not in previous]
    rows,coverage=select_pilot_rows(tok,eligible,max_length=512,per_kind=256,seed=261218)
    if len(rows)<2 or previous&{r["row_id"] for r in rows}:raise ValueError("Registered replay drift")
    groups=defaultdict(list)
    for row in rows:groups[row["source_kind"]].append(row)
    if set(groups)!={"synthetic_reference","verified_real_reference"}:raise ValueError("Both sources required")
    generated=[]
    for row in gen:
        enc=tok.encode_chat(row["messages"],max_length=512)
        if enc is None:raise ValueError("New training context")
        generated.append({**enc,"row_id":row["id"],"family":row["provenance"]["family"]})
    random.Random(261218).shuffle(generated)
    return groups,generated,coverage,len(previous)

def train_joint(model,tok,groups,generated,*,steps=256):
    if steps!=256 or len(generated)!=512:raise ValueError("Fixed bounded continuation")
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4,weight_decay=0.01)
    device=next(model.parameters()).device;seen=set();sources=Counter();families=Counter();losses=[]
    model.train()
    for i in range(steps):
        rr=[groups[k][i%len(groups[k])] for k in sorted(groups)]
        gg=generated[2*i:2*i+2]
        x,y=(v.to(device) for v in _collate_batch(rr+gg,tok.pad_token_id))
        opt.zero_grad(set_to_none=True)
        loss=model(x,labels=y)["loss"]
        if not torch.isfinite(loss):raise ValueError("Nonfinite joint loss")
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0);opt.step()
        seen.update(z["row_id"] for z in rr+gg)
        sources.update(z["source_kind"] for z in rr)
        families.update(z["family"] for z in gg);losses.append(float(loss.detach()))
    return dict(steps=steps,presentations=4*steps,distinct_examples=len(seen),generated_presentations=sum(families.values()),registered_presentations=dict(sources),generated_families=dict(families),first_loss=losses[0],last_loss=losses[-1],fresh_optimizer=True)


def score_against_v7(tasks,outputs,prior):
    from decimal import Decimal
    from .vincent_native.pilot_acceptance import numeric_answer
    from .paired_checkpoint_eval import canonical_hash
    if prior.get("schema")!="vincent-v3-v7-paired-quality-v1" or prior["provenance"]["task_sha256"]!=canonical_hash(tasks) or len(tasks)!=176 or len(outputs)!=176:
        raise ValueError("Prior evaluation identity mismatch")
    old={r["id"]:r for r in prior["details"]}
    if len(old)!=176 or set(old)!={t["id"] for t in tasks}:raise ValueError("Incomplete prior panel")
    details=[]
    for t,o in zip(tasks,outputs):
        p=old[t["id"]]
        if any(t[k]!=p[k] for k in ("panel","family","expected")):raise ValueError("Prior task drift")
        a=numeric_answer(o["generated_text"]);expected=Decimal(t["expected"])
        details.append(dict(id=t["id"],panel=t["panel"],family=t["family"],expected=t["expected"],
            v3_correct=p["baseline_correct"],v7_correct=p["candidate_correct"],v8_correct=a==expected,
            v8_parsed=a is not None,v8_answer=None if a is None else str(a),v8_reply_sha256=canonical_hash(o["generated_ids"])))
    def counts(rows):
        return dict(tested=len(rows),v3_correct=sum(r["v3_correct"] for r in rows),v7_correct=sum(r["v7_correct"] for r in rows),
            v8_correct=sum(r["v8_correct"] for r in rows),v8_parsed=sum(r["v8_parsed"] for r in rows),
            wins_vs_v7=sum(not r["v7_correct"] and r["v8_correct"] for r in rows),
            regressions_vs_v7=sum(r["v7_correct"] and not r["v8_correct"] for r in rows),
            v3_regressions_remaining=sum(r["v3_correct"] and not r["v8_correct"] for r in rows),
            v3_to_v7_regressions_recovered=sum(r["v3_correct"] and not r["v7_correct"] and r["v8_correct"] for r in rows))
    panels={p:counts([r for r in details if r["panel"]==p]) for p in sorted({r["panel"] for r in details})}
    return dict(overall=counts(details),panels=panels,families={f:counts([r for r in details if r["family"]==f]) for f in sorted({r["family"] for r in details})},details=details,
        fresh_external_acceptance=False,quality_acceptance=False,promotion_allowed=False,general_phase_locked=True)
