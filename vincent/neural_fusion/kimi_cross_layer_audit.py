"""New pinned Kimi router correspondence at two untested layers; no model execution."""
import json,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from .phase1_preflight import metadata
from .source_review import get
from . import router_correspondence as rc
ROOT=Path(__file__).parent
REPOS=("moonshotai/Kimi-K3","moonshotai/Kimi-K3.1-Pro")
def select_new_layers(indexes, prior_slot):
    common=set.intersection(*(set(x) for x in indexes))
    pairs=[]
    for key in common:
        m=re.fullmatch(r"language_model\.model\.layers\.(\d+)\.block_sparse_moe\.gate\.weight",key)
        if m and key!=prior_slot:pairs.append((int(m[1]),key))
    pairs.sort()
    if len(pairs)<2:raise ValueError("Insufficient new router layers")
    return [pairs[0][1],pairs[-1][1]]
def inventory(row):
    repo,rev=row["repo"],row["revision"]
    m=metadata(repo,revision=rev)
    if m.get("gated") is not False or m.get("private") is not False:raise ValueError("Restricted")
    files={x["rfilename"]:x for x in m["siblings"]}
    def url(n):return "https://huggingface.co/"+repo+"/resolve/"+rev+"/"+quote(n,safe="/")
    path=row["index"]; parent=path.rpartition("/")[0]
    idx=json.loads(get(url(path),cap=128*1024*1024))["weight_map"]
    idx={k:(v if v in files else parent+"/"+v) for k,v in idx.items()}
    names=set(idx.values())
    if len(idx)!=row["indexed_tensors"] or not names<=files.keys() or any(type(files[n].get("size")) is not int for n in names):raise ValueError("Index drift")
    return {"repo":repo,"revision":rev,"index":idx,"shards":[{"name":n,"bytes":files[n]["size"]} for n in names],"url":url}
def run():
    prior=json.loads((ROOT/"kimi_router_recovery_receipt_2026-12-13.json").read_text())
    recovery=json.loads((ROOT/"unresolved_recovery_receipt_2026-12-13.json").read_text())["sources"]
    by={r["repo"]:r for r in recovery}
    pinned={r["repo"]:r for r in prior["sources"]}
    if set(pinned)!=set(REPOS) or len({r["slot"] for r in pinned.values()})!=1:raise ValueError("Prior receipt mismatch")
    for repo in REPOS:
        if by[repo]["revision"]!=pinned[repo]["revision"] or not by[repo]["index_reconciled"]:raise ValueError("Revision drift")
    rc.MAX_ROUTER=16*1024*1024
    with ThreadPoolExecutor(max_workers=2) as pool:items=list(pool.map(inventory,[by[r] for r in REPOS]))
    old_slot=next(iter(pinned.values()))["slot"]
    slots=select_new_layers([x["index"] for x in items],old_slot)
    results=[]
    for key in slots:
        with ThreadPoolExecutor(max_workers=2) as pool:rs=list(pool.map(lambda x:rc.read_router(x,key),items))
        for item,(_,meta) in zip(items,rs):
            old=pinned[item["repo"]]
            if meta["shape"]!=old["shape"] or meta["dtype"]!=old["dtype"]:raise ValueError("Router schema drift")
        results.append({"slot":key,"sources":[{"repo":item["repo"],"revision":item["revision"],**meta} for item,(_,meta) in zip(items,rs)],"comparison":rc.correspondence(rs[0][0],rs[1][0])})
    return {"status":"BOUNDED_CROSS_LAYER_ROUTER_EVIDENCE","previous_layer_reused":old_slot,"previous_run_id":prior["run_id"],"layers":results,"full_native_alignment_verified":False,"merge_approved":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
