"""Bounded real tensor content audit, never a full checkpoint download or merge.

Fingerprints bind logical name, shape, dtype and complete stored payload. Equal
stored bytes are storage-equivalence evidence only; quantization scales, router
alignment and lineage still require independent verification.
"""
import hashlib,json,re,struct
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from .unified_preparation import inventory,FAMILIES
from .fusion_architecture import blueprint
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header,HEADER_CAP
from .fusion_optimization import canonical

MAX_TENSOR=256*1024
SLOTS=8

def fingerprint(slot,schema,payload):
    if len(payload)!=schema["bytes"] or not payload:raise ValueError("Incomplete tensor")
    return hashlib.sha256(canonical({"slot":slot,"schema":schema})+b"\0"+payload).hexdigest()

def pick_slots(items):
    common=set.intersection(*(set(x["index"]) for x in items))
    # Select across the depth of the network, not just first/final norm.
    names=sorted(k for k in common if re.search(r"(?:input_layernorm|post_attention_layernorm|pre_mlp_layernorm|post_mlp_layernorm|attention_norm|ffn_norm|norm)\.weight$",k))
    if len(names)<=SLOTS:return names
    return [names[i*(len(names)-1)//(SLOTS-1)] for i in range(SLOTS)]

def scan(item,slots):
    by={x["name"]:x for x in item["shards"]}
    grouped={}
    for k in slots:grouped.setdefault(item["index"][k],[]).append(k)
    result={"repo":item["repo"],"revision":item["revision"],"tensors":{},"errors":[],"header_bytes":0,"payload_bytes":0}
    for name,keys in grouped.items():
        s=by[name]
        try:
            r=BoundedRange(item["url"](name),s["bytes"],cap=8+HEADER_CAP+MAX_TENSOR*len(keys))
            n=struct.unpack("<Q",r.read(8))[0]
            if not 0<n<=HEADER_CAP or n+8>s["bytes"]:raise ValueError("Header size")
            raw=r.read(n);entries=parse_header(raw,s["bytes"])
            result["header_bytes"]+=8+n
            if set(entries)!={k for k,v in item["index"].items() if v==name}:raise ValueError("Index mismatch")
            for k in keys:
                v=entries[k];a,b=v["data_offsets"]
                if not 0<b-a<=MAX_TENSOR:
                    result["errors"].append({"slot":k,"reason":"SIZE_BOUND"});continue
                schema={"shape":v["shape"],"dtype":v["dtype"],"bytes":b-a}
                r.seek(8+n+a);payload=r.read(b-a)
                result["payload_bytes"]+=len(payload)
                result["tensors"][k]={"schema":schema,"fingerprint":fingerprint(k,schema,payload),"shard":name,"offset":8+n+a,"header_sha256":hashlib.sha256(raw).hexdigest(),"publisher_shard_sha256":s["publisher_sha256"]}
        except Exception as e:result["errors"].append({"shard":name,"reason":type(e).__name__})
    return result

def compare(a,b):
    common=sorted(set(a["tensors"])&set(b["tensors"]))
    equal=[k for k in common if a["tensors"][k]["fingerprint"]==b["tensors"][k]["fingerprint"]]
    return {"sources":[a["repo"],b["repo"]],"complete_tensors_compared":len(common),"exact_equal":equal,"different":[k for k in common if k not in equal],"equal_payload_bytes":sum(a["tensors"][k]["schema"]["bytes"] for k in equal),"merge_approved":False}

def run():
    p=blueprint();by={r["repo"]:r for r in p["models"]}
    wanted=[n for fam in FAMILIES for n in fam]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures={n:pool.submit(inventory,by[n]) for n in wanted}
        items={};errors=[]
        for n,f in futures.items():
            try:items[n]=f.result()
            except Exception as e:errors.append({"repo":n,"reason":type(e).__name__})
    jobs=[];pair_results=[];results={}
    with ThreadPoolExecutor(max_workers=5) as pool:
        for family in FAMILIES:
            group=[items[n] for n in family if n in items]
            if len(group)<2:continue
            slots=pick_slots(group)
            for item in group:jobs.append((item["repo"],pool.submit(scan,item,slots)))
        for n,f in jobs:results[n]=f.result()
    for family in FAMILIES:
        for a,b in combinations(family,2):
            if a in results and b in results:pair_results.append(compare(results[a],results[b]))
    return {"status":"BOUNDED_REAL_CONTENT_AUDIT","models_retained":len(p["models"]),"datasets_retained":len(p["datasets"]),"sources":list(results.values()),"pairs":pair_results,"inventory_errors":errors,"actual_merge":False,"full_weights_downloaded":False,"training_performed":False}

if __name__=="__main__":print(json.dumps(run(),indent=2))
