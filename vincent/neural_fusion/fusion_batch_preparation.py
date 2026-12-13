"""Independent parallel preparation jobs; bounded source evidence, not a merge."""
import argparse,gzip,hashlib,json,re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from urllib.parse import quote
from .fusion_architecture import blueprint
from .kimi_cross_layer_audit import inventory as kimi_inventory,REPOS as KIMI
from .unified_preparation import inventory,read_schema,compare_schema,sha,FAMILIES
from .phase1_preflight import metadata
from .source_review import get
from .fusion_optimization import canonical
from . import router_correspondence as rc
ROOT=Path(__file__).parent
def read_receipt(name):
    return json.loads((ROOT/name).read_text())
def schema_batch(outdir):
    recovery={r["repo"]:r for r in read_receipt("unresolved_recovery_receipt_2026-12-13.json")["sources"]}
    old={r["repo"]:r for r in read_receipt("kimi_expert_receipt_2026-12-13.json")["sources"]}
    with ThreadPoolExecutor(max_workers=2) as pool:items=list(pool.map(kimi_inventory,[recovery[r] for r in KIMI]))
    results=defaultdict(list)
    for item in items:
        if item["revision"]!=old[item["repo"]]["revision"] or len(item["shards"])!=96:raise ValueError("Kimi identity drift")
    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs=[(i["repo"],pool.submit(read_schema,i,s)) for i in items for s in i["shards"]]
        for repo,f in jobs:results[repo].append(f.result())
    summaries=[]
    for item in items:
        repo=item["repo"];rows=results[repo];schema={}
        for row in rows:
            for k,v in row.get("schema",{}).items():
                if k in schema:raise ValueError("Duplicate schema")
                schema[k]=v
        errors=[r for r in rows if "error" in r]
        complete=not errors and set(schema)==set(item["index"])
        manifest={"repo":repo,"revision":item["revision"],"complete":complete,"shards":[{k:v for k,v in r.items() if k!="schema"} for r in rows],"schema":schema}
        payload=canonical(manifest)
        name=repo.split("/")[1]+"-schema.json.gz"
        (outdir/name).write_bytes(gzip.compress(payload,mtime=0))
        summaries.append({"repo":repo,"revision":item["revision"],"complete":complete,"schema":schema,"schema_sha256":sha(canonical(schema)),"manifest_sha256":sha(payload),"manifest_file":name,"shards_read":len(rows)-len(errors),"tensor_count":len(schema),"range_bytes":sum(r.get("range_bytes",0) for r in rows),"errors":errors})
    cmp=compare_schema(*summaries)
    for r in summaries:r.pop("schema")
    return {"status":"KIMI_FULL_SCHEMA_BATCH","sources":summaries,"comparison":cmp,"payloads_downloaded":False,"merge_approved":False}
def new_router_slots(items,excluded):
    common=set.intersection(*(set(x["index"]) for x in items))
    keys=[]
    for k in common:
        m=re.search(r"\.layers\.(\d+)\.(?:mlp\.(?:gate|router)|block_sparse_moe\.gate)\.weight$",k)
        if m and k not in excluded:keys.append((int(m[1]),k))
    keys.sort()
    if len(keys)<2:raise ValueError("Insufficient distinct new routers")
    return [keys[0][1],keys[-1][1]]
def router_batch():
    bp=blueprint();by={r["repo"]:r for r in bp["models"]}
    old={r["repo"]:r for r in read_receipt("router_correspondence_receipt_2026-12-13.json")["sources"]}
    results=[];errors=[]
    for family in FAMILIES:
        try:
            if any(by[r]["revision"]!=old[r]["revision"] for r in family):raise ValueError("Pinned revision drift")
            with ThreadPoolExecutor(max_workers=3) as pool:items=list(pool.map(inventory,[by[r] for r in family]))
            keys=new_router_slots(items,{old[r]["slot"] for r in family})
            for k in keys:
                with ThreadPoolExecutor(max_workers=3) as pool:rs=list(pool.map(lambda i:rc.read_router(i,k),items))
                for repo,(_,m) in zip(family,rs):
                    if m["shape"]!=old[repo]["shape"] or m["dtype"]!=old[repo]["dtype"]:raise ValueError("Router schema drift")
                pairs=[]
                for a,b in combinations(range(len(items)),2):
                    c=rc.correspondence(rs[a][0],rs[b][0])
                    pairs.append({"sources":[family[a],family[b]],**c})
                results.append({"slot":k,"sources":[{"repo":repo,"revision":by[repo]["revision"],**m} for repo,(_,m) in zip(family,rs)],"pairs":pairs})
        except Exception as e:errors.append({"family":family,"error":type(e).__name__+":"+str(e)[:160]})
    return {"status":"GLM_MINIMAX_NEW_ROUTER_LAYERS","layers":results,"errors":errors,"native_expert_alignment_verified":False,"merge_approved":False}
def terms_one(row):
    repo,rev=row["repo"],row["revision"];out={"repo":repo,"revision":rev,"documents":{},"tokenizer":{},"contribution_approved":False}
    try:
        m=metadata(repo,revision=rev)
        out["declared_license"]=(m.get("cardData") or {}).get("license")
        if m.get("private") is not False or m.get("gated") is not False:raise ValueError("Restricted")
        files={x["rfilename"] for x in m["siblings"]}
        def read(n,cap):return get("https://huggingface.co/"+repo+"/resolve/"+rev+"/"+quote(n,safe="/"),cap=cap)
        for n in ("config.json","params.json","quantization_config.json","quantize_config.json","compression_config.json","README.md","LICENSE","LICENSE.md","LICENSE.txt","NOTICE"):
            if n not in files:continue
            try:
                raw=read(n,2*1024*1024);s=raw.decode("utf-8")
                entry={"sha256":sha(raw),"bytes":len(raw)}
                if n.endswith(".json"):
                    d=json.loads(s)
                    wanted=("model_type","architectures","quantization_config","quantization","weight_dtype","dtype","torch_dtype","num_hidden_layers","hidden_size","num_local_experts","n_routed_experts","num_experts_per_tok","text_config","language_config")
                    entry["fields"]={k:d[k] for k in wanted if k in d}
                    if n!="config.json" and n!="params.json":entry["format_config"]=d
                else:
                    pat=r"license|redistribut|commercial|attribution|derivativ|based on|base.model|continued training|fine.tuned from|mxfp4|fp4|packed|e8m0|quantiz"
                    entry["evidence_lines"]=[{"line":i+1,"text":v[:400]} for i,v in enumerate(s.splitlines()) if re.search(pat,v,re.I)][:40]
                out["documents"][n]=entry
            except Exception as e:out["documents"][n]={"error":type(e).__name__}
        for n in ("tokenizer.json","tokenizer.model","tokenizer_config.json","chat_template.jinja","special_tokens_map.json"):
            if n in files:
                try:raw=read(n,32*1024*1024);out["tokenizer"][n]={"sha256":sha(raw),"bytes":len(raw)}
                except Exception as e:out["tokenizer"][n]={"error":type(e).__name__}
        out["status"]="PINNED_SOURCE_DOCUMENT_EVIDENCE"
    except Exception as e:out.update(status="SOURCE_EVIDENCE_UNAVAILABLE",error=type(e).__name__+":"+str(e)[:120])
    return out
def terms_batch():
    rows=blueprint()["models"]
    with ThreadPoolExecutor(max_workers=6) as pool:results=list(pool.map(terms_one,rows))
    return {"status":"ALL_ACTIVE_PINNED_SOURCE_TERMS","sources":results,"contribution_approved":0,"training_performed":False}
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["schema","routers","terms"]);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    result={"schema":lambda:schema_batch(a.out),"routers":router_batch,"terms":terms_batch}[a.stage]()
    (a.out/"receipt.json").write_text(json.dumps(result,indent=2))
    if a.stage=="schema":print(json.dumps(result,indent=2))
    elif a.stage=="routers":
        print(json.dumps({"status":result["status"],"layers":[{"slot":x["slot"],"pairs":[{k:v for k,v in p.items() if k!="mapping"} for p in x["pairs"]]} for x in result["layers"]],"errors":result["errors"]},indent=2))
    else:print(json.dumps({"status":result["status"],"sources":[{"repo":x["repo"],"status":x["status"],"documents":list(x["documents"]),"tokenizer":list(x["tokenizer"]),"declared_license":x.get("declared_license")} for x in result["sources"]]},indent=2))
    if a.stage=="schema" and not all(r["complete"] for r in result["sources"]):raise SystemExit("Incomplete schema; partial evidence retained")
    if a.stage=="routers" and result["errors"]:raise SystemExit("Partial router evidence retained")
if __name__=="__main__":main()
