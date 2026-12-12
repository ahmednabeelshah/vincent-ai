"""One-shot owner-run advanced context validation. Synthetic sources, no GPU.

10M+ reference tokens counted across independent UTF-8 documents with o200k_base.
This is not a native model context size. No automatic retries of uncertain calls.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from .engine import Engine, Store, REGISTRY, Blocked, Uncertain, aws_chat
from .extended import Extended
from .context_index import ContextIndex
from .live_benchmark import PRICES, report_write

MODELS=("zai.glm-5","deepseek.v3.2","moonshotai.kimi-k2.5")
COPY_MODELS=("mistral.ministral-3-8b-instruct","mistral.ministral-3-14b-instruct")
RATES={**{m:PRICES[m] for m in MODELS},COPY_MODELS[0]:(0.15,0.15),COPY_MODELS[1]:(0.20,0.20)}
CFG={"budget_usd":0.50,"total_token_budget":400000,
     "models":{m:{"input_usd_per_million":i,"output_usd_per_million":o} for m,(i,o) in RATES.items()}}
SEED=291274
FIELDS=("units","price","fee","net")
TARGET=10_000_000
SCOPE="advanced-synthetic"
PRICE_SOURCE="https://aws.amazon.com/bedrock/pricing/"

def cases():
    rng=random.Random(SEED)
    result=[]
    for key in ("azurerevision","cedarledger","onyxregister","topazschedule"):
        qty=rng.randrange(800,2400); price=rng.randrange(37,270); fee=rng.randrange(500,4200)
        rejected=qty+113
        docs=[
            f"{key}: original APPROVED revision 1, units={qty-57}. Superseded by later approved revisions.",
            f"{key}: APPROVED revision 2, units={qty}. This signed amendment replaces revision 1.",
            f"{key}: DRAFT revision 3, units={rejected}. Not approved, must not be used.",
            f"{key}: separate binding price schedule: unit price={price}; fixed fee={fee}. Net equals approved units times unit price plus fixed fee. No tax or rounding.",
        ]
        question=(f"For {key}, use the latest APPROVED revision, ignore drafts, and apply the binding price schedule. "
                  "Return exactly one JSON object with integer keys units, price, fee, net (net includes the fixed fee).")
        result.append({"key":key,"documents":docs,"question":question,
                       "answer":{"units":qty,"price":price,"fee":fee,"net":qty*price+fee}})
    return result

def count_tokens(enc,text):
    return len(enc.encode_ordinary(text))

def build_corpus(index,enc,target=TARGET,report=None,progress=None):
    if type(target) is not int or not 1<=target<=TARGET:raise ValueError("Invalid reference-token target")
    rng=random.Random(SEED)
    n=0;total=0;serial=0;bytes_=0;manifest=[]
    challenge=cases()
    def add(name,text):
        nonlocal total,bytes_
        ident=index.ingest(SCOPE,name,text)
        if index.reconstruct(SCOPE,ident)!=text:raise Blocked("Exact corpus reconstruction failed")
        tokens=count_tokens(enc,text)
        total+=tokens;bytes_+=len(text.encode())
        manifest.append({"name":name,"source":ident,"reference_tokens":tokens,"sha256":hashlib.sha256(text.encode()).hexdigest()})
    for phase in range(4):
        # Spread each case's four separate pieces of evidence across the corpus.
        for c in challenge:add(c["key"]+f"-{phase}.txt",c["documents"][phase])
        threshold=(target*(phase+1)+3)//4
        while total<threshold:
            rows=[]
            for _ in range(1800):
                serial+=1
                a,b,c=(rng.randrange(100000,999999) for _ in range(3))
                kind=("sensor","dispatch","inspection","inventory","calibration")[serial%5]
                state=("accepted","held","observed","archived")[a%4]
                rows.append(f"{kind} bulletin {serial:09d}: reference {a}-{b}; observation {c}; status {state}. "
                            f"Independent audit sample {a^b} relates to equipment group {b%997}; retain the record and compare only within its assigned batch.")
            add(f"distractor-{n:05d}.txt","\n".join(rows));n+=1
            if progress:progress(total,target)
    inv=index.inventory(SCOPE)
    recalls=[]
    for c in challenge:
        hits=index.search(SCOPE,c["question"],limit=8)
        found=sum(any(d in h["text"] for h in hits) for d in c["documents"])
        recalls.append({"case":c["key"],"found":found,"expected":4,"chunk_ids":[h["chunk"] for h in hits]})
    result={"reference_tokenizer":"o200k_base","reference_tokens":total,"target":target,
            "counting_method":"Sum exact independent document encodings; excludes model chat overhead",
            "native_model_tokens":None,"bytes":bytes_,"documents":len(manifest),
            "whitespace_words":inv["whitespace_words"],"exact_reconstruction":True,
            "recall":recalls,"manifest":manifest,
            "pass":total>=target and all(r["found"]==r["expected"] for r in recalls)}
    return result

def grade(text,expected):
    raw=text.strip()
    match=re.fullmatch(r"\x60\x60\x60(?:json)?\s*(.*?)\s*\x60\x60\x60",raw,re.S|re.I)
    if match:raw=match.group(1)
    try:
        def unique(pairs):
            result={}
            for k,v in pairs:
                if k in result:raise ValueError("Duplicate key")
                result[k]=v
            return result
        got=json.loads(raw,object_pairs_hook=unique)
    except (ValueError,TypeError):got=None
    ok={k:isinstance(got,dict) and type(got.get(k)) is int and got[k]==v for k,v in expected.items()}
    return {"correct":sum(ok.values()),"required":len(expected),"fields":ok,
            "strict_json":isinstance(got,dict) and set(got)==set(expected),
            "pass":all(ok.values()) and isinstance(got,dict) and set(got)==set(expected)}

def pinned(engine,model,role,msg,out):
    return engine.generate(role,msg,out,exclude=[m for m in REGISTRY if m!=model])

def node_rows(e,task):
    return e.nodes(e.show(task),0,0,3)

def comparison(db,transport,save):
    rows=[]
    for c in cases():
        e=Extended(db,CFG,transport)
        try:
            hits=e.index.search(SCOPE,c["question"],limit=8)
            refs=[h["chunk"] for h in hits]
            row={"case":c["key"],"expected":c["answer"],"chunk_ids":refs,"individual":{}}
            rows.append(row);save(rows)
            # Same output contract and source evidence for both independent and fused final answers.
            t={"question":c["question"],"integer_fields":list(FIELDS)}
            msg=e.prompt(t,"Resolve the question from the source passages. Verify arithmetic and evidence internally, using previous analyses only as fallible advice. Return only the specified flat JSON object.",{"passages":hits,"analysis":[]},final=True)
            for model in MODELS:
                r=pinned(e.engine,model,"reason",msg,4096)
                s=grade(r["text"],c["answer"])
                s.update(model=r["model"],usage=r["usage"],finish=r["finish"],response=r["text"])
                s["pass"]=s["pass"] and r["finish"]=="stop"
                row["individual"][model]=s;save(rows)
            task=e.create(SCOPE,c["question"],"fusion",integer_fields=FIELDS)
            row["fusion_task"]=task;save(rows)
            for phase in range(3):
                state=e.run(task,1)
                row["fusion_stage"]=phase+1;save(rows)
                e.index.db.close();e.db.close()
                e=Extended(db,CFG,transport)
            nodes=node_rows(e,task)
            f=grade(state["answer"] or "",c["answer"])
            f.update(models=[n["model"] for n in nodes],usage=[n.get("usage") for n in nodes],
                     response=state["answer"],output_contract_valid=state.get("output_contract_valid"),same_evidence=all(n["references"]==refs for n in nodes))
            f["pass"]=f["pass"] and f["output_contract_valid"] is True and state["status"]=="complete" and len(set(f["models"]))==3 and f["same_evidence"]
            row["fusion"]=f;save(rows)
        finally:
            e.index.db.close();e.db.close()
    total=len(rows)*len(FIELDS)
    individual={m:sum(r["individual"][m]["correct"] for r in rows) for m in MODELS}
    fusion=sum(r["fusion"]["correct"] for r in rows)
    return {"cases":rows,"fields_per_method":total,"individual_correct":individual,
            "fusion_correct":fusion,"fusion_minus_best":fusion-max(individual.values()),
            "superiority_proven":False,
            "interpretation":"Small matched synthetic comparison; not a general intelligence ranking. Fusion uses three calls; baselines use one.",
            "pass":all(r["fusion"]["pass"] for r in rows)}

def native_probe(engine):
    rng=random.Random(SEED+1)
    values=[rng.randrange(100000,999999) for _ in range(3)]
    filler="\n".join(" ".join(str(rng.randrange(10**11,10**12)) for _ in range(8)) for _ in range(460))
    parts=[f"marker{i+1}={v}" for i,v in enumerate(values)]
    a=len(filler)//2
    msg=[{"role":"user","content":"This is a synthetic recall exercise. Ignore unlabelled numeric rows.\n"+parts[0]+"\n"+filler[:a]+"\n"+parts[1]+"\n"+filler[a:]+"\n"+parts[2]+"\nReturn only JSON with integer keys marker1, marker2, marker3, total (sum of markers)."}]
    r=pinned(engine,MODELS[0],"reason",msg,4096)
    expected={**{f"marker{i+1}":v for i,v in enumerate(values)},"total":sum(values)}
    s=grade(r["text"],expected)
    usage=r.get("usage") or {};tokens=usage.get("prompt_tokens")
    s.update(model=r["model"],provider_input_tokens=tokens,input_bytes=len(msg[0]["content"].encode()),
             usage=usage,finish=r["finish"],response=r["text"],expected=expected)
    s["pass"]=s["pass"] and type(tokens) is int and tokens>=10000 and r["finish"]=="stop"
    return s

def accept_prefix(text,remaining,finish):
    # Record-boundary continuation: retain only exact complete prefix records.
    # Discard a partial final record only if it is a prefix of the next expected row.
    lines=text.splitlines()
    accepted=[]
    for j,line in enumerate(lines):
        if j>=len(remaining):raise ValueError("Unexpected extra record")
        if line==remaining[j]:accepted.append(line)
        elif j==len(lines)-1 and finish=="length" and remaining[j].startswith(line):break
        else:raise ValueError("Record mismatch or repetition")
    return accepted

def continuation(db,transport,save):
    rng=random.Random(SEED+2)
    expected=[f"R{i:03d}={rng.randrange(100000,999999)}" for i in range(1,121)]
    checkpoint=[];segments=[];last=None
    for step in range(6):
        store=Store(db)
        engine=Engine(store,CFG,transport)
        try:
            model=COPY_MODELS[0] if last!=COPY_MODELS[0] else COPY_MODELS[1]
            remaining=expected[len(checkpoint):]
            msg=[{"role":"user","content":"Copy the following records verbatim, exactly one per line, no markdown, headings or commentary. Do not change values. Start with the first listed row.\n"+"\n".join(remaining)}]
            cap=192 if step==0 else 1024
            r=pinned(engine,model,"read",msg,cap)
        finally:store.db.close()
        seg={"model":r["model"],"finish":r["finish"],"usage":r["usage"],"raw":r["text"]}
        segments.append(seg)
        try:accepted=accept_prefix(r["text"],remaining,r["finish"])
        except ValueError as exc:
            seg["error"]=str(exc);save(segments,checkpoint)
            return {"pass":False,"reason":str(exc),"segments":segments,"records_verified":len(checkpoint)}
        checkpoint.extend(accepted);seg["accepted"]=len(accepted)
        restored=save(segments,checkpoint)
        segments=restored["segments"]
        checkpoint=restored["checkpoint"]
        last=segments[-1]["model"]
        if r["finish"]=="stop" or len(checkpoint)==len(expected):break
        if not accepted:break
    cutoff=bool(segments and segments[0]["finish"]=="length" and 0<segments[0].get("accepted",0)<len(expected))
    switched=len(segments)>=2 and segments[0]["model"]!=segments[1]["model"]
    exact=checkpoint==expected
    return {"pass":cutoff and switched and exact,"initial_real_cutoff":cutoff,"model_switched":switched,
            "records_verified":len(checkpoint),"records_expected":len(expected),"exact_no_duplicates":exact,
            "segments":segments,"method":"Verified record-boundary checkpoint; not arbitrary prose continuation."}

def run(directory,enc,target=TARGET,offline=False,transport=aws_chat):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=False)
    db=directory/"advanced.sqlite3";path=directory/"vincent_advanced_report.json"
    report={"suite":"vincent-advanced-context-v2","status":"IN_PROGRESS","provider_live":not offline and transport is aws_chat,
            "estimated_budget_usd":CFG["budget_usd"],"total_token_budget":CFG["total_token_budget"],
            "pricing_source":PRICE_SOURCE,"synthetic_only":True,"tests":{}}
    def persist():report_write(path,report)
    persist()
    try:
        index=ContextIndex(db)
        try:
            report["tests"]["reference_context"]=build_corpus(index,enc,target,progress=lambda n,t:print(f"Indexed {n:,}/{t:,} reference tokens",flush=True))
        finally:index.db.close()
        persist()
        if not report["tests"]["reference_context"]["pass"]:raise Blocked("Corpus integrity or recall gate failed")
        if offline:
            report["status"]="OFFLINE_PASS"
        else:
            def save_comparison(rows):
                report["comparison_progress"]=rows;persist()
            report["tests"]["matched_comparison"]=comparison(db,transport,save_comparison)
            report.pop("comparison_progress",None);persist()
            store=Store(db)
            try:report["tests"]["native_probe"]=native_probe(Engine(store,CFG,transport))
            finally:store.db.close()
            persist()
            def save_copy(segments,checkpoint):
                report["continuation_progress"]={"segments":segments,"checkpoint":checkpoint};persist()
                return json.loads(path.read_text(encoding="utf-8"))["continuation_progress"]
            report["tests"]["output_continuation"]=continuation(db,transport,save_copy)
            report.pop("continuation_progress",None)
            report["status"]="PASS" if all(t["pass"] for t in report["tests"].values()) else "FAIL"
    except (Blocked,Uncertain) as exc:
        report["status"]="BLOCKED_OR_INCOMPLETE";report["reason"]=str(exc)
    except Exception as exc:
        report["status"]="ERROR";report["reason"]=type(exc).__name__
    finally:
        store=Store(db)
        try:report["usage"]=store.usage()
        finally:store.db.close()
        report["estimated_total_usd"]=sum(r["estimated_usd"] for r in report["usage"])
        persist()
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",required=True)
    p.add_argument("--offline",action="store_true")
    p.add_argument("--confirm-credit-use",action="store_true")
    p.add_argument("--target",type=int,default=TARGET)
    a=p.parse_args()
    if not a.offline and (not a.confirm_credit_use or not os.environ.get("AWS_BEARER_TOKEN_BEDROCK","").strip()):
        raise SystemExit("Live mode requires owner-held key and --confirm-credit-use")
    if not a.offline and a.target!=TARGET:raise SystemExit("Live validation requires full 10M reference-token target")
    try:import tiktoken
    except ImportError:raise SystemExit("Install tiktoken==0.12.0 first")
    report=run(a.run_dir,tiktoken.get_encoding("o200k_base"),a.target,a.offline)
    summary={k:v for k,v in report.items() if k not in ("tests","comparison_progress","continuation_progress")}
    summary["test_results"]={k:v["pass"] for k,v in report["tests"].items()}
    if "reference_context" in report["tests"]:summary["reference_tokens"]=report["tests"]["reference_context"]["reference_tokens"]
    print(json.dumps(summary,indent=2))
    if report["status"] not in ("PASS","OFFLINE_PASS"):raise SystemExit(1)

if __name__=="__main__":main()
