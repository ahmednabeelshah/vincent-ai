"""Exact aligned byte comparisons on new real tensor groups, no weight rewriting."""
import hashlib,json,re,struct
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from .fusion_architecture import blueprint
from .kimi_cross_layer_audit import inventory as kimi_inventory,REPOS as KIMI
from .unified_preparation import inventory,FAMILIES
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header,HEADER_CAP
ROOT=Path(__file__).parent
CHUNK=1024*1024
MAX_TENSOR=32*1024*1024
MAX_SOURCE=128*1024*1024
def select(items,layer,expert):
    common=set.intersection(*(set(x["index"]) for x in items))
    pat=re.compile(r"(?:language_model\.)?model\.layers\."+str(layer)+r"\.(?:mlp|block_sparse_moe)\.experts\."+str(expert)+r"\.(?:w[123]|gate_proj|up_proj|down_proj)\.weight(?:_packed)?$")
    weights=sorted(k for k in common if pat.fullmatch(k))
    if len(weights)!=3 or len({k.rsplit(".",1)[0] for k in weights})!=3:raise ValueError("Unknown or ambiguous projection layout")
    groups={}
    for k in weights:
        prefix=k.rsplit(".",1)[0]+"."
        keys=sorted(x for x in common if x.startswith(prefix))
        for i in items:
            if keys!=sorted(x for x in i["index"] if x.startswith(prefix)):raise ValueError("Companion mismatch")
        if k.endswith("_packed") and prefix+"weight_scale" not in keys:raise ValueError("Missing packed scale")
        groups[k]=keys
    return groups
def fingerprint(raw):
    return {"sha256":hashlib.sha256(raw).hexdigest(),"chunks":[{"offset":i,"bytes":len(raw[i:i+CHUNK]),"sha256":hashlib.sha256(raw[i:i+CHUNK]).hexdigest()} for i in range(0,len(raw),CHUNK)]}
def inspect(item,groups):
    by={s["name"]:s for s in item["shards"]}
    shards={}
    for key in sorted({k for v in groups.values() for k in v}):shards.setdefault(item["index"][key],[]).append(key)
    out={};total=0
    for name,keys in shards.items():
        size=by[name]["bytes"]
        r=BoundedRange(item["url"](name),size,cap=8+HEADER_CAP+MAX_TENSOR*len(keys))
        n=struct.unpack("<Q",r.read(8))[0]
        if not 0<n<=HEADER_CAP:raise ValueError("Header bound")
        header=parse_header(r.read(n),size)
        for key in keys:
            v=header[key];a,b=v["data_offsets"];length=b-a
            if not 0<length<=MAX_TENSOR or total+length>MAX_SOURCE:raise ValueError("Payload bound")
            r.seek(8+n+a);raw=r.read(length);total+=length
            out[key]={"shape":v["shape"],"dtype":v["dtype"],"bytes":length,**fingerprint(raw)}
    return {"repo":item["repo"],"revision":item["revision"],"tensors":out,"groups":groups,"payload_bytes":total}
def compare(a,b):
    if a["groups"]!=b["groups"]:raise ValueError("Group layout mismatch")
    groups=[]
    for w,keys in a["groups"].items():
        rows=[]
        for k in keys:
            x=a["tensors"][k];y=b["tensors"][k]
            same_schema=all(x[f]==y[f] for f in ("shape","dtype","bytes"))
            chunks=zip(x["chunks"],y["chunks"]) if same_schema else []
            exact_bytes=sum(c["bytes"] for c,d in chunks if c==d)
            rows.append({"slot":k,"schema_equal":same_schema,"full_digest_equal":same_schema and x["sha256"]==y["sha256"],"aligned_matching_bytes":exact_bytes,"compared_bytes":x["bytes"] if same_schema else 0})
        groups.append({"projection":w,"tensors":rows,"complete_group_digest_equal":all(x["full_digest_equal"] for x in rows),"semantic_redundancy_verified":False})
    return {"sources":[a["repo"],b["repo"]],"groups":groups,"aligned_matching_bytes":sum(x["aligned_matching_bytes"] for g in groups for x in g["tensors"]),"compared_bytes":sum(x["compared_bytes"] for g in groups for x in g["tensors"]),"physical_storage_savings_realized":0,"merge_approved":False}
def run():
    bp=blueprint();by={x["repo"]:x for x in bp["models"]}
    recovery={r["repo"]:r for r in json.loads((ROOT/"unresolved_recovery_receipt_2026-12-13.json").read_text())["sources"]}
    results=[];errors=[]
    for family,layer,loader in [(FAMILIES[0],3,lambda r:inventory(by[r])),(FAMILIES[1],61,lambda r:inventory(by[r])),(KIMI,51,lambda r:kimi_inventory(recovery[r]))]:
        try:
            with ThreadPoolExecutor(max_workers=3) as pool:items=list(pool.map(loader,family))
            if any(i["revision"]!=by[i["repo"]]["revision"] for i in items):raise ValueError("Revision drift")
            groups=select(items,layer,1)
            with ThreadPoolExecutor(max_workers=3) as pool:rs=list(pool.map(lambda i:inspect(i,groups),items))
            results.append({"layer":layer,"expert":1,"sources":rs,"comparisons":[compare(a,b) for a,b in combinations(rs,2)]})
        except Exception as e:errors.append({"family":family,"error":type(e).__name__+":"+str(e)[:180]})
    return {"status":"BOUNDED_EXPERT_CHUNK_EVIDENCE","families":results,"errors":errors,"semantic_pruning_performed":False,"weights_fused":False}
if __name__=="__main__":
    r=run()
    Path("expert-chunks.json").write_text(json.dumps(r,indent=2))
    print(json.dumps({"status":r["status"],"families":[{"layer":f["layer"],"expert":f["expert"],"sources":[{"repo":s["repo"],"revision":s["revision"],"payload_bytes":s["payload_bytes"],"tensor_count":len(s["tensors"])} for s in f["sources"]],"comparisons":f["comparisons"]} for f in r["families"]],"errors":r["errors"]},indent=2))
    if r["errors"]:raise SystemExit("Partial evidence retained")
