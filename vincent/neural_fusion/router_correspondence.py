"""Real router correspondence probe: bounded complete router matrices, no expert merge."""
import json,struct,re,hashlib
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from .unified_preparation import inventory,FAMILIES
from .fusion_architecture import blueprint
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header,HEADER_CAP
from .source_review import get

MAX_ROUTER=8*1024*1024
def slots(items):
    common=set.intersection(*(set(x["index"]) for x in items))
    keys=sorted(k for k in common if re.search(r"\.mlp\.(?:gate|router)\.weight$|\.block_sparse_moe\.gate\.weight$",k))
    if not keys:raise ValueError("No recognized router keys")
    return [keys[len(keys)//2]]

def read_router(item,key):
    import numpy as np
    name=item["index"][key];s=next(s for s in item["shards"] if s["name"]==name)
    r=BoundedRange(item["url"](name),s["bytes"],cap=8+HEADER_CAP+MAX_ROUTER)
    n=struct.unpack("<Q",r.read(8))[0]
    if not 0<n<=HEADER_CAP:raise ValueError("Header length")
    h=r.read(n);v=parse_header(h,s["bytes"])[key]
    a,b=v["data_offsets"]
    if len(v["shape"])!=2 or not 0<b-a<=MAX_ROUTER:raise ValueError("Router size")
    r.seek(8+n+a);raw=r.read(b-a)
    if v["dtype"]=="BF16":arr=(np.frombuffer(raw,dtype="<u2").astype(np.uint32)<<16).view(np.float32)
    elif v["dtype"] in ("F16","F32"):arr=np.frombuffer(raw,dtype={"F16":"<f2","F32":"<f4"}[v["dtype"]]).astype(np.float32)
    else:raise ValueError("Unsupported router dtype")
    arr=arr.reshape(v["shape"])
    if not np.isfinite(arr).all():raise ValueError("Nonfinite router")
    return arr,{"slot":key,"shape":v["shape"],"dtype":v["dtype"],"payload_bytes":len(raw),"payload_sha256":hashlib.sha256(raw).hexdigest(),"shard":name}

def correspondence(a,b):
    import numpy as np
    from scipy.optimize import linear_sum_assignment
    if a.shape!=b.shape or a.ndim!=2:raise ValueError("Router shape mismatch")
    a=a.astype(np.float64);b=b.astype(np.float64)
    an=np.linalg.norm(a,axis=1);bn=np.linalg.norm(b,axis=1)
    if np.any(an==0) or np.any(bn==0):raise ValueError("Zero router row")
    sim=(a/an[:,None])@(b/bn[:,None]).T
    rows,cols=linear_sum_assignment(-sim)
    vals=sim[rows,cols]
    best=np.argmax(sim,axis=1)
    return {"experts":len(rows),"identity_assignment_count":int(np.sum(rows==cols)),"identity_cosine_mean":float(np.diag(sim).mean()),"assigned_cosine_mean":float(vals.mean()),"assigned_cosine_min":float(vals.min()),"mutual_best_count":int(sum(best[i]==j and np.argmax(sim[:,j])==i for i,j in zip(rows,cols))),"mapping":cols.tolist(),"expert_weight_alignment_verified":False,"merge_approved":False}

def run():
    bp=blueprint();by={r["repo"]:r for r in bp["models"]};out=[];pairs=[];errors=[]
    for fam in FAMILIES:
        try:
            with ThreadPoolExecutor(max_workers=3) as p:items=list(p.map(inventory,[by[n] for n in fam]))
            key=slots(items)[0]
            with ThreadPoolExecutor(max_workers=3) as p:rs=list(p.map(lambda i:read_router(i,key),items))
            for i,(_,meta) in zip(items,rs):
                cfg=json.loads(get(i["url"]("config.json"),cap=2*1024*1024))
                expected=cfg.get("n_routed_experts") or cfg.get("num_local_experts")
                if expected!=meta["shape"][0]:raise ValueError("Router expert axis not verified")
                out.append({"repo":i["repo"],"revision":i["revision"],**meta,"router_experts":expected,"license_declared":i["license_declared"],"docs":i["docs"]})
            for a,b in combinations(range(len(items)),2):
                pairs.append({"sources":[fam[a],fam[b]],**correspondence(rs[a][0],rs[b][0])})
        except Exception as e:errors.append({"family":fam,"error":type(e).__name__+":"+str(e)[:180]})
    return {"status":"ROUTER_CORRESPONDENCE_PROBE","sources":out,"pairs":pairs,"errors":errors,"models_retained":len(bp["models"]),"datasets_retained":len(bp["datasets"]),"native_graph_verified":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
