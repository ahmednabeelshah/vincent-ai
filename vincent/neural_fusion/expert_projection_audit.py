"""Check actual expert projection content and numeric formats at inspected router layers.
No inference, source code execution, full model acquisition, or parameter rewriting.
"""
import json,re,struct,hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from .unified_preparation import inventory,FAMILIES
from .fusion_architecture import blueprint
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header,HEADER_CAP
from .source_review import get

LIMIT=32*1024*1024
def selected(items,layer):
    common=set.intersection(*(set(i["index"]) for i in items))
    pattern=re.compile(r"^model\.layers\."+str(layer)+r"\.(?:mlp|block_sparse_moe)\.experts\.(\d+)\.(?:gate_proj|up_proj|down_proj|w1|w2|w3)\.weight$")
    matches={k:pattern.match(k) for k in common}
    matches={k:m for k,m in matches.items() if m}
    ids=sorted({int(m[1]) for m in matches.values()})
    if not ids:raise ValueError("Expert key layout unresolved")
    # One complete expert from each of two positions; no claim of full alignment.
    chosen={ids[0],ids[len(ids)//2]}
    return sorted(k for k,m in matches.items() if int(m[1]) in chosen)

def inspect(item,keys):
    import numpy as np
    by={s["name"]:s for s in item["shards"]};group={}
    for k in keys:group.setdefault(item["index"][k],[]).append(k)
    arrays={};out={};errors=[]
    for name,ks in group.items():
        try:
            s=by[name];r=BoundedRange(item["url"](name),s["bytes"],cap=8+HEADER_CAP+LIMIT*len(ks))
            n=struct.unpack("<Q",r.read(8))[0]
            if not 0<n<=HEADER_CAP:raise ValueError("Header length")
            raw=r.read(n);entries=parse_header(raw,s["bytes"])
            for k in ks:
                v=entries[k];a,b=v["data_offsets"]
                if not 0<b-a<=LIMIT:raise ValueError("Expert projection bound")
                r.seek(8+n+a);data=r.read(b-a)
                scales=[q for q in item["index"] if q.startswith(k.rsplit(".",1)[0]+".") and ("scale" in q or "zero_point" in q)]
                out[k]={"shape":v["shape"],"dtype":v["dtype"],"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest(),"quantization_companions":sorted(scales)}
                if not scales and v["dtype"] in ("BF16","F16","F32"):
                    if v["dtype"]=="BF16":x=(np.frombuffer(data,dtype="<u2").astype(np.uint32)<<16).view(np.float32)
                    else:x=np.frombuffer(data,dtype={"F16":"<f2","F32":"<f4"}[v["dtype"]]).astype(np.float32)
                    if not np.isfinite(x).all():raise ValueError("Nonfinite projection")
                    arrays[k]=x
        except Exception as e:errors.append({"shard":name,"error":type(e).__name__+":"+str(e)[:100]})
    return {"repo":item["repo"],"revision":item["revision"],"projections":out,"errors":errors},arrays

def compare(a,b):
    import numpy as np
    x,xa=a;y,ya=b
    keys=sorted(set(x["projections"])&set(y["projections"]))
    sims={}
    for k in sorted(set(xa)&set(ya)):
        if xa[k].shape!=ya[k].shape:continue
        u=xa[k].astype(np.float64);v=ya[k].astype(np.float64)
        den=np.linalg.norm(u)*np.linalg.norm(v)
        if den:sims[k]=float(np.dot(u,v)/den)
    return {"sources":[x["repo"],y["repo"]],"complete_projection_pairs":len(keys),"exact_matches":sum(x["projections"][k]==y["projections"][k] for k in keys),"numeric_cosines":sims,"quantized_content_only":len(keys)-len(sims),"merge_approved":False}

def run():
    bp=blueprint();by={r["repo"]:r for r in bp["models"]};out=[];pairs=[];errors=[]
    for fam,layer in zip(FAMILIES,(52,37)):
        try:
            with ThreadPoolExecutor(max_workers=3) as p:items=list(p.map(inventory,[by[n] for n in fam]))
            keys=selected(items,layer)
            with ThreadPoolExecutor(max_workers=3) as p:rs=list(p.map(lambda i:inspect(i,keys),items))
            out.extend(r[0] for r in rs)
            pairs.extend(compare(a,b) for a,b in combinations(rs,2))
        except Exception as e:errors.append({"family":fam,"error":type(e).__name__+":"+str(e)[:140]})
    return {"status":"BOUNDED_EXPERT_PROJECTION_AUDIT","sources":out,"pairs":pairs,"errors":errors,"full_expert_alignment_verified":False,"training_performed":False,"models_retained":len(bp["models"]),"datasets_retained":len(bp["datasets"])}
if __name__=="__main__":print(json.dumps(run(),indent=2))
