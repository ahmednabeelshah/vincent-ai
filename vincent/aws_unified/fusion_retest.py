"""Retest only the failed matched comparison on the original advanced corpus.

Preserves the original report, passed gates and cumulative budget ledger.
No re-indexing or repeated native/continuation calls. Requires original local DB.
"""
import argparse,hashlib,json,os
from pathlib import Path
from .advanced_benchmark import CFG,SCOPE,cases,comparison,report_write
from .context_index import ContextIndex
from .engine import Store,Blocked,Uncertain,aws_chat

def verify_original(directory):
    original=directory/"vincent_advanced_report.json"
    db=directory/"advanced.sqlite3"
    if not original.is_file() or not db.is_file():raise Blocked("Original report and database required")
    raw=original.read_bytes()
    old=json.loads(raw)
    tests=old.get("tests",{})
    if old.get("suite")!="vincent-advanced-context-v2" or old.get("provider_live") is not True or old.get("status")!="FAIL":
        raise Blocked("Expected original failed live advanced report")
    if not all(tests.get(k,{}).get("pass") is True for k in ("reference_context","native_probe","output_continuation")) or tests.get("matched_comparison",{}).get("pass") is not False:
        raise Blocked("Original gates do not match targeted retest")
    ix=ContextIndex(db)
    try:
        if ix.db.execute("PRAGMA quick_check").fetchone()[0]!="ok":raise Blocked("Database integrity failure")
        ref=tests["reference_context"]
        manifest=ref["manifest"]
        current=ix.db.execute("SELECT id,name,digest FROM sources WHERE scope=?",(SCOPE,)).fetchall()
        expected={(m["source"],m["name"],m["sha256"]) for m in manifest}
        if len(current)!=len(manifest) or set(current)!=expected:raise Blocked("Corpus manifest mismatch")
        if ref["reference_tokens"]<10_000_000 or sum(m["reference_tokens"] for m in manifest)!=ref["reference_tokens"]:raise Blocked("Reference token manifest mismatch")
        for m in manifest:
            text=ix.reconstruct(SCOPE,m["source"])
            if hashlib.sha256(text.encode()).hexdigest()!=m["sha256"]:raise Blocked("Source content mismatch")
        for c,r in zip(cases(),ref["recall"]):
            hits=ix.search(SCOPE,c["question"],limit=8)
            if c["key"]!=r["case"] or [h["chunk"] for h in hits]!=r["chunk_ids"]:raise Blocked("Original evidence changed")
    finally:ix.db.close()
    s=Store(db)
    try:
        if s.db.execute("SELECT COUNT(*) FROM calls WHERE state IN ('reserved','uncertain')").fetchone()[0]:raise Blocked("Unresolved previous API call")
        def normalized(rows):
            return sorted((x["model"],x["calls"],x["input"],x["output"],round(x["estimated_usd"],10)) for x in rows)
        if normalized(s.usage())!=normalized(old["usage"]):raise Blocked("Original usage ledger differs; do not blindly repeat calls")
    finally:s.db.close()
    return old,hashlib.sha256(raw).hexdigest()

def run(directory,transport=aws_chat):
    directory=Path(directory)
    result=directory/"vincent_fusion_retest.json"
    if result.exists():raise Blocked("Retest report already exists; inspect instead of overwriting")
    old,digest=verify_original(directory)
    # Exclusive marker before any calls, so a crash cannot restart the same run blindly.
    with result.open("x",encoding="utf-8") as f:f.write("{}")
    db=directory/"advanced.sqlite3"
    report={"suite":"vincent-fusion-contract-retest-v1","status":"IN_PROGRESS",
            "provider_live":transport is aws_chat,"original_sha256":digest,
            "original_status":old["status"],"original_estimated_usd":old["estimated_total_usd"],
            "preserved_gates":{k:old["tests"][k]["pass"] for k in ("reference_context","native_probe","output_continuation")},
            "reference_tokens":old["tests"]["reference_context"]["reference_tokens"],
            "budget_usd_cumulative":CFG["budget_usd"],"tests":{}}
    def persist():report_write(result,report)
    persist()
    try:
        def save(rows):
            report["progress"]=rows;persist()
            print(f"Comparison: {len(rows)} cases started; {sum('fusion' in r for r in rows)} completed",flush=True)
        report["tests"]["matched_comparison"]=comparison(db,transport,save)
        report.pop("progress",None)
        report["status"]="PASS" if report["tests"]["matched_comparison"]["pass"] else "FAIL"
    except (Blocked,Uncertain) as e:
        report["status"]="BLOCKED_OR_INCOMPLETE";report["reason"]=str(e)
    except Exception as e:
        report["status"]="ERROR";report["reason"]=type(e).__name__
    finally:
        s=Store(db)
        try:report["usage"]=s.usage()
        finally:s.db.close()
        report["estimated_total_usd"]=sum(r["estimated_usd"] for r in report["usage"])
        report["incremental_estimated_usd"]=report["estimated_total_usd"]-old["estimated_total_usd"]
        persist()
    return report

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--run-dir",required=True)
    p.add_argument("--confirm-credit-use",action="store_true")
    a=p.parse_args()
    if not a.confirm_credit_use or not os.environ.get("AWS_BEARER_TOKEN_BEDROCK","").strip():raise SystemExit("Owner-held AWS key and --confirm-credit-use required")
    try:r=run(a.run_dir)
    except Blocked as e:raise SystemExit(str(e)) from None
    print(json.dumps({k:v for k,v in r.items() if k not in ("tests","progress")},indent=2))
    if "matched_comparison" in r["tests"]:
        m=r["tests"]["matched_comparison"]
        print(json.dumps({k:v for k,v in m.items() if k!="cases"},indent=2))
    if r["status"]!="PASS":raise SystemExit(1)
if __name__=="__main__":main()
