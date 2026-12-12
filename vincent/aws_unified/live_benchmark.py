"""Owner-run live phase-1 validation. Synthetic data only. No GPU, no new credentials.

Uses the actual ContextIndex, Extended and Engine, with no mocked output in live mode.
Local estimated budget is not a provider billing cap. No retries of ambiguous calls.
"""
from __future__ import annotations
import argparse
import json
import os
import random
from pathlib import Path
from .engine import Engine, Store, Blocked, Uncertain, aws_chat
from .extended import Extended

PRICES={
    "zai.glm-5": (1.00,3.20),
    "deepseek.v3.2": (0.62,1.85),
    "moonshotai.kimi-k2.5": (0.60,3.00),
    "zai.glm-4.7-flash": (0.07,0.40),
}
PRICE_SOURCE="https://aws.amazon.com/bedrock/pricing/"
CONFIG={"budget_usd":0.25,"total_token_budget":150000,
        "models":{m:{"input_usd_per_million":i,"output_usd_per_million":o} for m,(i,o) in PRICES.items()}}

def corpus(seed=8401):
    rng=random.Random(seed)
    vals=[rng.randrange(100000,999999) for _ in range(3)]
    keys=["cobaltanchor","mapleanchor","quartzanchor"]
    filler="routine archive maintenance inventory notes "*66667
    # More than a million whitespace words, no answer values in the query.
    raw=" ".join([f"{k} verified allocation {v}."+" "+filler for k,v in zip(keys,vals)])
    return raw,keys,vals

def score(text,vals):
    import re
    clean=text.replace(",","")
    found=[v for v in vals if re.search(r"(?<!\d)"+str(v)+r"(?!\d)",clean)]
    total=sum(vals)
    return {"values_found":len(found),"values_required":len(vals),
            "sum_correct":bool(re.search(r"(?<!\d)"+str(total)+r"(?!\d)",clean)),
            "pass":len(found)==len(vals) and bool(re.search(r"(?<!\d)"+str(total)+r"(?!\d)",clean))}

def report_write(path,report):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    os.replace(tmp,path)

def close_extended(e):
    e.index.db.close()
    e.db.close()

def run_suite(directory,transport=aws_chat,seed=8401):
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=False)
    db=directory/"benchmark.sqlite3"
    result=directory/"vincent_live_context_report.json"
    report={"suite":"vincent-extended-context-v1","status":"IN_PROGRESS","pricing_source":PRICE_SOURCE,
            "estimated_budget_usd":0.25,"token_budget":150000,"synthetic_only":True,
            "provider_live":transport is aws_chat,"tests":{},"limits":"Corpus words are not native context tokens; budget is estimated."}
    report_write(result,report)
    e=None
    try:
        raw,keys,vals=corpus(seed)
        q="Find the verified allocations for "+" ".join(keys)+". Return each exact integer and their arithmetic sum."
        e=Extended(db,CONFIG,transport)
        source=e.index.ingest("benchmark","synthetic.txt",raw)
        inv=e.index.inventory("benchmark")
        hits=e.index.search("benchmark",q,limit=8)
        recall=all(any(k in h["text"] and str(v) in h["text"] for h in hits) for k,v in zip(keys,vals))
        integrity=e.index.reconstruct("benchmark",source)==raw
        report["tests"]["indexed_memory"]={**inv,"exact_reconstruction":integrity,"distant_anchor_recall":recall,"pass":integrity and recall and inv["whitespace_words"]>=1_000_000}
        report_write(result,report)
        if not report["tests"]["indexed_memory"]["pass"]:raise Blocked("Index test failed")
        # Actual 3-stage context workflow, reopening the same database between stages.
        task=e.create("benchmark",q,"fusion")
        for stage in range(3):
            w=e.run(task,1)
            report["fusion_progress"]={"task":task,"stage":stage+1,"state":w["status"]}
            report_write(result,report)
            close_extended(e);e=Extended(db,CONFIG,transport)
        nodes=e.nodes(w,0,0,3)
        final=e.show(task)
        s=score(final["answer"] or "",vals)
        s["distinct_models"]=len({n["model"] for n in nodes})
        s["models"]=[n["model"] for n in nodes]
        s["usage"]=[n.get("usage") for n in nodes]
        s["pass"]=s["pass"] and s["distinct_models"]==3 and final["status"]=="complete"
        report["tests"]["live_fusion"]=s
        report_write(result,report)
        # Original multi-step engine: one economical reader and one writer, state persists.
        plan=[
            {"role":"read","instruction":f"Source data: record alpha has value {vals[0]}, record beta has value {vals[1]}. Return both values without changing them.","max_output":512},
            {"role":"write","instruction":"Use previous stage data. Write a one-sentence report containing both exact values and their arithmetic sum. No additional facts.","max_output":1024},
        ]
        ident=e.engine.create("Preserve exact values across a model handoff.",plan)
        first=e.engine.run(ident,1)
        close_extended(e);e=Extended(db,CONFIG,transport)
        second=e.engine.run(ident,1)
        seg=second["segments"]
        h=score(seg[-1]["text"],vals[:2]) if len(seg)==2 else {"pass":False}
        h["models"]=[x["model"] for x in seg]
        h["pass"]=h["pass"] and first["index"]==1 and second["status"]=="complete" and len(set(h["models"]))==2
        report["tests"]["live_handoff"]=h
        report_write(result,report)
        # One direct native long prompt (approximate size; actual usage from provider).
        # This does not send the full indexed corpus.
        long_text=("ordinary archive routine inventory review "*1000)
        msg=[{"role":"user","content":f"Three records are separated by filler. First {keys[0]}={vals[0]}.\n"+long_text[:15000]+f"\nSecond {keys[1]}={vals[1]}.\n"+long_text[15000:30000]+f"\nThird {keys[2]}={vals[2]}.\nReturn all three exact numbers and their arithmetic sum only."}]
        out=e.engine.generate("reason",msg,2048,exclude=[m for m in PRICES if m!="zai.glm-5"])
        n=score(out["text"],vals)
        n.update(model=out["model"],input_bytes=len(msg[0]["content"].encode()),usage=out["usage"],finish=out["finish"])
        n["pass"]=n["pass"] and out["finish"]=="stop"
        report["tests"]["native_long_prompt"]=n
        report["status"]="PASS" if all(x["pass"] for x in report["tests"].values()) else "FAIL"
    except (Blocked,Uncertain) as exc:
        report["status"]="BLOCKED_OR_INCOMPLETE"
        report["reason"]=str(exc)
    except Exception as exc:
        report["status"]="ERROR"
        report["reason"]=type(exc).__name__
    finally:
        # Read the shared persisted ledger, including reserved/uncertain calls.
        s=Store(db)
        report["usage"]=s.usage()
        report["estimated_total_usd"]=sum(r["estimated_usd"] for r in report["usage"])
        s.db.close()
        if e is not None:
            close_extended(e)
        report_write(result,report)
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",required=True)
    p.add_argument("--confirm-credit-use",action="store_true")
    args=p.parse_args()
    if not args.confirm_credit_use:raise SystemExit("Use --confirm-credit-use after verifying credit eligibility and rates.")
    if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK","").strip():raise SystemExit("Set the existing Bedrock API key in your local environment.")
    print(json.dumps(run_suite(args.run_dir),indent=2))
if __name__=="__main__":main()
