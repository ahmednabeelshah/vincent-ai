"""Reference MXFP4 numerical audit; not publisher native kernel parity."""
import hashlib,json,struct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from .kimi_cross_layer_audit import inventory,REPOS
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header,HEADER_CAP
from .source_review import get
ROOT=Path(__file__).parent
def decode(packed,scale):
    import numpy as np
    if packed.ndim!=2 or scale.ndim!=2 or packed.dtype!=np.uint8 or scale.dtype!=np.uint8:raise ValueError("Storage schema")
    m,n=packed.shape
    if n%16 or scale.shape!=(m,n//16) or np.any(scale==255):raise ValueError("Invalid E8M0 layout")
    lut=np.array([0,.5,1,1.5,2,3,4,6,-0.,-.5,-1,-1.5,-2,-3,-4,-6],dtype=np.float64)
    vals=np.empty((m,n*2),dtype=np.float64)
    vals[:,0::2]=lut[packed&15];vals[:,1::2]=lut[packed>>4]
    vals*=np.repeat(np.exp2(scale.astype(np.float64)-127),32,axis=1)
    if not np.isfinite(vals).all():raise ValueError("Nonfinite decode")
    return vals
def read(item,key,prior):
    import numpy as np
    name=item["index"][key];s=next(s for s in item["shards"] if s["name"]==name)
    r=BoundedRange(item["url"](name),s["bytes"],cap=8+HEADER_CAP+32*1024*1024)
    n=struct.unpack("<Q",r.read(8))[0]
    if not 0<n<=HEADER_CAP:raise ValueError("Header bound")
    v=parse_header(r.read(n),s["bytes"])[key];a,b=v["data_offsets"]
    if not 0<b-a<=32*1024*1024 or v["dtype"]!="U8" or v["shape"]!=prior["shape"]:raise ValueError("Schema drift")
    r.seek(8+n+a);raw=r.read(b-a)
    if hashlib.sha256(raw).hexdigest()!=prior["sha256"]:raise ValueError("Prior payload hash drift")
    return np.frombuffer(raw,dtype=np.uint8).reshape(v["shape"])
def probe(item,prior):
    cfg=json.loads(get(item["url"]("config.json"),cap=2*1024*1024))["text_config"]["quantization_config"]
    q=cfg["config_groups"]["group_0"]["weights"]
    if cfg["format"]!="mxfp4-pack-quantized" or q["group_size"]!=32 or q["num_bits"]!=4 or q["scale_dtype"]!="torch.uint8":raise ValueError("Unverified format")
    key=next(k for k in sorted(prior["weight_groups"]) if ".layers.1." in k and ".w1." in k)
    scale=key.rsplit(".",1)[0]+".weight_scale"
    x=decode(read(item,key,prior["tensor_evidence"][key]),read(item,scale,prior["tensor_evidence"][scale]))
    return x,{"repo":item["repo"],"revision":item["revision"],"slot":key,"shape":list(x.shape),"prior_hashes_verified":True}
def run():
    import numpy as np
    rec={x["repo"]:x for x in json.loads((ROOT/"unresolved_recovery_receipt_2026-12-13.json").read_text())["sources"]}
    prior=json.loads((ROOT/"kimi_expert_receipt_2026-12-13.json").read_text())
    old={x["repo"]:x for x in prior["sources"]}
    with ThreadPoolExecutor(max_workers=2) as pool:items=list(pool.map(inventory,[rec[r] for r in REPOS]))
    if any(i["revision"]!=old[i["repo"]]["revision"] for i in items):raise ValueError("Revision drift")
    with ThreadPoolExecutor(max_workers=2) as pool:rs=list(pool.map(lambda i:probe(i,old[i["repo"]]),items))
    (x,a),(y,b)=rs
    if x.shape!=y.shape:raise ValueError("Logical shape mismatch")
    u=x.ravel();v=y.ravel();den=np.linalg.norm(u)*np.linalg.norm(v)
    if not den or not np.isfinite(den):raise ValueError("Invalid norm")
    return {"status":"KIMI_MXFP4_REFERENCE_COMPARISON","sources":[a,b],"reference_cosine":float(np.dot(u,v)/den),"exact_decoded_equal":bool(np.array_equal(x,y)),"reference_format":"OCP E2M1 low nibble first / E8M0 exponent bias 127 / group32","publisher_native_kernel_parity_verified":False,"merge_approved":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
