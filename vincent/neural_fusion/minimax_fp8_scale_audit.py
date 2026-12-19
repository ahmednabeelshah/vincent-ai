"""Bounded FP8 block-scale evidence at a new layer, not native-kernel validation."""
import hashlib,json,math,re,struct
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from .unified_preparation import inventory
from .fusion_architecture import blueprint
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header,HEADER_CAP
from .source_review import get
ROOT=Path(__file__).parent
REPOS=("MiniMaxAI/MiniMax-M2","MiniMaxAI/MiniMax-M2.1","MiniMaxAI/MiniMax-M2.5")
LIMIT=16*1024*1024
def decode_e4m3fn(raw,shape):
    import numpy as np
    x=np.frombuffer(raw,dtype=np.uint8)
    if x.size!=math.prod(shape):raise ValueError("FP8 length")
    exp=(x>>3)&15;mant=x&7
    if np.any((exp==15)&(mant==7)):raise ValueError("Nonfinite FP8")
    v=np.where(exp==0,mant.astype(np.float32)*2**-9,
               (1+mant.astype(np.float32)/8)*np.exp2(exp.astype(np.float32)-7))
    return np.copysign(v,np.where(x&128,-1,1)).astype(np.float32).reshape(shape)
def scaled_matrix(raw,shape,scales,block=(128,128)):
    import numpy as np
    if len(shape)!=2 or any(n<=0 for n in shape):raise ValueError("Invalid matrix")
    m,n=shape;h,w=block
    if (h,w)!=(128,128) or scales.shape!=((m+h-1)//h,(n+w-1)//w):raise ValueError("Scale layout mismatch")
    if not np.isfinite(scales).all() or np.any(scales<=0):raise ValueError("Invalid scales")
    x=decode_e4m3fn(raw,shape)
    y=x*np.repeat(np.repeat(scales,h,axis=0),w,axis=1)[:m,:n]
    if not np.isfinite(y).all():raise ValueError("Nonfinite dequantized matrix")
    return y
def read_tensor(item,key):
    name=item["index"][key];s=next(x for x in item["shards"] if x["name"]==name)
    r=BoundedRange(item["url"](name),s["bytes"],cap=8+HEADER_CAP+LIMIT)
    n=struct.unpack("<Q",r.read(8))[0]
    if not 0<n<=HEADER_CAP:raise ValueError("Header length")
    h=r.read(n);v=parse_header(h,s["bytes"])[key];a,b=v["data_offsets"]
    if not 0<b-a<=LIMIT:raise ValueError("Tensor bound")
    r.seek(8+n+a);raw=r.read(b-a)
    return raw,{"slot":key,"shape":v["shape"],"dtype":v["dtype"],"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest(),"shard":name}
def select(items):
    common=set.intersection(*(set(x["index"]) for x in items))
    pattern=re.compile(r"model\.layers\.(\d+)\.(?:mlp|block_sparse_moe)\.experts\.0\.(?:gate_proj|up_proj|down_proj|w1|w2|w3)\.weight")
    matches={}
    for key in common:
        m=pattern.fullmatch(key)
        if m and int(m[1])!=37 and key+"_scale_inv" in common:
            matches.setdefault(int(m[1]),[]).append(key)
    eligible=[n for n,keys in matches.items() if len(keys)==3]
    if not eligible:raise ValueError("No new layer with all weight_scale_inv companions")
    return sorted(matches[min(eligible)])
def inspect(item,keys):
    import numpy as np
    cfg=json.loads(get(item["url"]("config.json"),cap=2*1024*1024))
    q=cfg.get("quantization_config",{})
    if q.get("quant_method")!="fp8" or q.get("fmt")!="float8_e4m3fn" or q.get("weight_block_size")!=[128,128]:raise ValueError("Unverified FP8 config")
    results={};arrays={}
    for key in keys:
        raw,w=read_tensor(item,key);sr,s=read_tensor(item,key+"_scale_inv")
        if w["dtype"]!="F8_E4M3" or s["dtype"]!="F32":raise ValueError("Unsupported stored format")
        scales=np.frombuffer(sr,dtype="<f4").reshape(s["shape"])
        x=scaled_matrix(raw,w["shape"],scales)
        results[key]={"weight":w,"scale":s,"scale_min":float(scales.min()),"scale_max":float(scales.max()),"decoded_norm":float(np.linalg.norm(x.astype(np.float64)))}
        arrays[key]=x
    return {"repo":item["repo"],"revision":item["revision"],"block_size":q["weight_block_size"],"projections":results},arrays
def compare(a,b):
    import numpy as np
    x,xa=a;y,ya=b
    comparisons={}
    for k in sorted(xa):
        u=xa[k].astype(np.float64).ravel();v=ya[k].astype(np.float64).ravel()
        if u.shape!=v.shape:raise ValueError("Shape mismatch")
        den=np.linalg.norm(u)*np.linalg.norm(v)
        if den<=0:raise ValueError("Zero norm")
        comparisons[k]={"reference_scaled_cosine":float(np.dot(u,v)/den),"decoded_exact_equal":bool(np.array_equal(u,v)),"stored_weight_and_scale_exact_equal":x["projections"][k]["weight"]["sha256"]==y["projections"][k]["weight"]["sha256"] and x["projections"][k]["scale"]["sha256"]==y["projections"][k]["scale"]["sha256"]}
    return {"sources":[x["repo"],y["repo"]],"comparisons":comparisons,"merge_approved":False}
def run():
    bp=blueprint();by={x["repo"]:x for x in bp["models"]}
    prior=json.loads((ROOT/"expert_projection_receipt_2026-12-13.json").read_text())
    old={x["repo"]:x["revision"] for x in prior["sources"]}
    if any(by[r]["revision"]!=old[r] for r in REPOS):raise ValueError("Revision drift")
    with ThreadPoolExecutor(max_workers=3) as pool:items=list(pool.map(inventory,[by[r] for r in REPOS]))
    keys=select(items)
    with ThreadPoolExecutor(max_workers=3) as pool:results=list(pool.map(lambda x:inspect(x,keys),items))
    return {"status":"BOUNDED_FP8_REFERENCE_SCALE_EVIDENCE","previous_run_reused":prior["run_id"],"sources":[x[0] for x in results],"pairs":[compare(a,b) for a,b in combinations(results,2)],"native_kernel_parity_verified":False,"full_expert_alignment_verified":False,"merge_approved":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
