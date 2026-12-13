"""Bounded real expert tensor evidence at Kimi router-verified layers."""
import json,re,hashlib,struct,math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .kimi_cross_layer_audit import inventory,REPOS
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header,HEADER_CAP
from .source_review import get
ROOT=Path(__file__).parent
MAX_TENSOR=32*1024*1024
MAX_SOURCE=192*1024*1024
def select(items,layers):
    common=set.intersection(*(set(i["index"]) for i in items))
    selected={}
    for layer in layers:
        prefix=f"language_model.model.layers.{layer}.block_sparse_moe.experts.0."
        keys=sorted(k for k in common if k.startswith(prefix))
        weights=[k for k in keys if re.fullmatch(r"(?:w[123]|gate_proj|up_proj|down_proj)\.weight(?:_packed)?",k[len(prefix):])]
        if len(weights)!=3:
            # Unknown native storage is evidence, not permission to guess layout.
            raise ValueError("Unresolved expert layout at "+str(layer)+": "+repr(keys[:12]))
        if len({k.rsplit(".",1)[0] for k in weights})!=3:raise ValueError("Ambiguous expert projections")
        for item in items:
            for w in weights:
                if w.endswith(".weight_packed") and w.rsplit(".",1)[0]+".weight_scale" not in item["index"]:raise ValueError("Packed weight scale missing")
        selected[layer]=weights
    return selected
def group_keys(item,weight):
    prefix=weight.rsplit(".",1)[0]+"."
    return sorted(k for k in item["index"] if k.startswith(prefix))
def inspect(item,selected):
    import numpy as np
    by={s["name"]:s for s in item["shards"]}
    cfg=json.loads(get(item["url"]("config.json"),cap=2*1024*1024))
    keys=sorted({k for w in selected for k in group_keys(item,w)})
    groups={}
    for k in keys:groups.setdefault(item["index"][k],[]).append(k)
    evidence={};decoded={};transferred=0;payload=0
    for shard,ks in groups.items():
        size=by[shard]["bytes"]
        r=BoundedRange(item["url"](shard),size,cap=8+HEADER_CAP+MAX_TENSOR*len(ks))
        n=struct.unpack("<Q",r.read(8))[0]
        if not 0<n<=HEADER_CAP:raise ValueError("Header cap")
        h=r.read(n);entries=parse_header(h,size)
        for k in ks:
            v=entries[k];a,b=v["data_offsets"];length=b-a
            row={"shape":v["shape"],"dtype":v["dtype"],"bytes":length,"shard":shard,"complete":False}
            if 0<length<=MAX_TENSOR and payload+length<=MAX_SOURCE:
                r.seek(8+n+a);raw=r.read(length);payload+=length
                row.update(complete=True,sha256=hashlib.sha256(raw).hexdigest())
                if k.endswith(".weight") and v["dtype"] in ("BF16","F16","F32") and k in selected and group_keys(item,k)==[k]:
                    x=(np.frombuffer(raw,dtype="<u2").astype(np.uint32)<<16).view(np.float32) if v["dtype"]=="BF16" else np.frombuffer(raw,dtype={"F16":"<f2","F32":"<f4"}[v["dtype"]]).astype(np.float32)
                    if not np.isfinite(x).all():raise ValueError("Nonfinite")
                    decoded[k]=x
            evidence[k]=row
        transferred+=r.transferred
    return {"repo":item["repo"],"revision":item["revision"],"quantization_config":cfg.get("quantization_config"),"tensor_evidence":evidence,"weight_groups":{k:group_keys(item,k) for k in selected},"payload_bytes":payload,"range_bytes":transferred},decoded
def compare(a,b):
    import numpy as np
    x,xa=a;y,ya=b
    out=[]
    for key,keys in x["weight_groups"].items():
        other=y["weight_groups"][key]
        xx=x["tensor_evidence"];yy=y["tensor_evidence"]
        complete=keys==other and all(xx[k]["complete"] and yy[k]["complete"] for k in keys)
        if key.endswith(".weight_packed"):
            complete=complete and key.rsplit(".",1)[0]+".weight_scale" in keys
        fields=("shape","dtype","bytes","sha256")
        exact=complete and all(all(xx[k][f]==yy[k][f] for f in fields) for k in keys)
        cosine=None
        if key in xa and key in ya and xx[key]["shape"]==yy[key]["shape"]:
            u=xa[key].astype(np.float64);v=ya[key].astype(np.float64)
            den=np.linalg.norm(u)*np.linalg.norm(v)
            if den>0:cosine=float(np.dot(u,v)/den)
        out.append({"weight":key,"companion_groups_equal":keys==other,"complete_group_read":complete,"stored_group_exact_equal":exact,"unquantized_reference_cosine":cosine,"semantic_equivalence_verified":False})
    return out
def run():
    prior=json.loads((ROOT/"kimi_cross_layer_receipt_2026-12-13.json").read_text())
    recovery=json.loads((ROOT/"unresolved_recovery_receipt_2026-12-13.json").read_text())["sources"]
    rows={x["repo"]:x for x in recovery}
    layers=[]
    for layer in prior["layers"]:
        if layer["comparison"]["identity_assignment_count"]!=896 or layer["comparison"]["mutual_best_count"]!=896:raise ValueError("Router evidence incomplete")
        layers.append(int(re.search(r"\.layers\.(\d+)\.",layer["slot"])[1]))
        for source in layer["sources"]:
            if rows[source["repo"]]["revision"]!=source["revision"]:raise ValueError("Revision drift")
    with ThreadPoolExecutor(max_workers=2) as pool:items=list(pool.map(inventory,[rows[r] for r in REPOS]))
    keys=[k for group in select(items,layers).values() for k in group]
    with ThreadPoolExecutor(max_workers=2) as pool:rs=list(pool.map(lambda x:inspect(x,keys),items))
    return {"status":"KIMI_BOUNDED_EXPERT_EVIDENCE","router_run_reused":prior["run_id"],"layers":layers,"sources":[r[0] for r in rs],"pairs":compare(*rs),"full_native_alignment_verified":False,"merge_approved":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
