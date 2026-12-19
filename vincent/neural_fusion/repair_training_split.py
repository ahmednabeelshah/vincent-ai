"""Conservative structured split repair, using the previously built corpus."""
import collections,gzip,hashlib,json,re
from pathlib import Path
from .build_trading_corpus import normalized,digest
from .unified_trading import PINNED_COMMIT
def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def rows(path):
    with (gzip.open(path,"rt",encoding="utf-8") if path.suffix==".gz" else path.open(encoding="utf-8")) as f:
        for line in f:yield json.loads(line)
def signature(row):
    meta=row.get("meta") or {};params=meta.get("params")
    if not isinstance(params,dict) or not meta.get("variant"):return None
    return digest(json.dumps([meta["variant"],params],sort_keys=True,separators=(",",":")))
def trade(row):
    p=(row.get("meta") or {}).get("provenance") or {}
    return p.get("signal_id"),p.get("created_ms"),p.get("closed_ms")
def run(root,prior,out):
    root=Path(root)/"data/quant";prior=Path(prior);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    old=json.loads((prior/"receipt.json").read_text())
    source=prior/"reference-exact-clean.jsonl"
    if old["source_commit"]!=PINNED_COMMIT or sha(source)!=old["sha256"]:raise ValueError("Prior corpus hash mismatch")
    manifest=json.loads((root/"corpus_v1/manifest.json").read_text())
    synth=root/"corpus_v1/train.jsonl.gz"
    if sha(synth)!=manifest["files"]["train.jsonl"]["sha256"]:raise ValueError("Pinned structured training source mismatch")
    real=root/"real_v2/train.jsonl"
    from .unified_trading import TRAIN_ASSETS
    if sha(real)!=TRAIN_ASSETS[1][1]:raise ValueError("Real source hash mismatch")
    held_params=set();held_trades=set();times=[];held_unstructured=0
    for rel,info in old["holdouts"].items():
        path=root/rel
        if sha(path)!=info["sha256"]:raise ValueError("Held-out hash drift")
        for row in rows(path):
            item=row.get("item",row)
            sig=signature(item);sid,start,end=trade(item)
            if sig:held_params.add(sig)
            if sid:held_trades.add(sid)
            if sid and type(start) is int:times.append(start)
            if not sig and not sid:held_unstructured+=1
    cutoff=min(times) if times else None
    meta={}
    for path in (synth,real):
        for row in rows(path):
            k=digest(normalized(row["prompt"]))
            if k in meta:raise ValueError("Ambiguous source prompt")
            meta[k]=row
    counts=collections.Counter();keep=out/"reference-structured-clean.jsonl"
    h=hashlib.sha256();coverage=collections.Counter()
    with keep.open("xb") as f:
        for line in source.open("rb"):
            row=json.loads(line);m=meta.get(row["id"])
            if m is None:raise ValueError("Missing structured provenance")
            sig=signature(m);sid,start,end=trade(m)
            if sig:coverage["parameter_signature"]+=1
            if sid:coverage["trade_id"]+=1
            if sid and type(start) is int and type(end) is int:coverage["timed_trade"]+=1
            if not sig and not sid:coverage["unstructured"]+=1
            if sig and sig in held_params:counts["cross_split_parameter_match"]+=1;continue
            if sid and sid in held_trades:counts["cross_split_trade_id"]+=1;continue
            if sid and (type(start) is not int or type(end) is not int or start>end or cutoff is None):counts["unverified_trade_time"]+=1;continue
            if sid and end>=cutoff:counts["trade_time_crossing"]+=1;continue
            f.write(line);h.update(line);counts["retained"]+=1
    if sum(counts.values())!=old["retained_rows"] or not counts["retained"]:raise ValueError("Row reconciliation")
    report={"status":"STRUCTURED_REFERENCE_SPLIT_REPAIRED","prior_sha256":old["sha256"],"output_sha256":h.hexdigest(),"counts":dict(counts),"coverage":dict(coverage),"heldout_parameter_signatures":len(held_params),"heldout_trade_ids":len(held_trades),"earliest_heldout_trade_created_ms":cutoff,"heldout_unstructured_rows":held_unstructured,"arbitrary_semantic_equivalence_verified":False,"training_performed":False}
    (out/"receipt.json").write_text(json.dumps(report,indent=2))
    return report
if __name__=="__main__":
    import argparse
    a=argparse.ArgumentParser();a.add_argument("--root",required=True);a.add_argument("--prior",required=True);a.add_argument("--out",required=True);v=a.parse_args()
    print(json.dumps(run(v.root,v.prior,v.out),indent=2))
