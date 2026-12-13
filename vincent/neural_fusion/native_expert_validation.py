"""Run actual pinned GLM expert weights through the official Transformers CPU MLP.

Prior verified tensor ranges are reacquired only to perform new numerical work;
no full checkpoint, teacher generation, optimizer step or source weight merge.
"""
import argparse, hashlib, json, math, struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from .unified_preparation import inventory
from .fusion_architecture import blueprint
from .phase1_preflight import BoundedRange
from .compatibility_probe import parse_header, HEADER_CAP
from .source_review import get

ROOT=Path(__file__).parent
REPOS=("zai-org/GLM-4.6","zai-org/GLM-4.7")
PREFIX="model.layers.3.mlp.experts.1."
PROJECTIONS=("gate_proj","up_proj","down_proj")
CAP=64*1024*1024

def digest(raw):return hashlib.sha256(raw).hexdigest()

def source_record(item, old):
    """Read precisely the prior checked three tensor ranges, verify each digest."""
    import numpy as np
    import torch
    if item["repo"]!=old["repo"] or item["revision"]!=old["revision"]:raise ValueError("Source revision drift")
    config_raw=get(item["url"]("config.json"),cap=2*1024*1024)
    config=json.loads(config_raw)
    if config["model_type"]!="glm4_moe" or config["hidden_act"]!="silu" or config.get("quantization_config"):raise ValueError("Unsupported GLM architecture")
    h,m=config["hidden_size"],config["moe_intermediate_size"]
    if type(h) is not int or type(m) is not int or not 0<h<=8192 or not 0<m<=4096:raise ValueError("Expert dimension bounds")
    expected={k+".weight":(m,h) if k!="down_proj" else (h,m) for k in PROJECTIONS}
    groups={}
    for key in expected:
        slot=PREFIX+key
        if slot not in old["tensors"]:raise ValueError("Missing prior hash")
        groups.setdefault(item["index"][slot],[]).append((key,slot))
    by={s["name"]:s["bytes"] for s in item["shards"]}
    weights={};hashes={};transferred=0
    for shard,slots in groups.items():
        reader=BoundedRange(item["url"](shard),by[shard],cap=CAP+HEADER_CAP+8)
        n=struct.unpack("<Q",reader.read(8))[0]
        if not 0<n<=HEADER_CAP:raise ValueError("Invalid header")
        header=parse_header(reader.read(n),by[shard])
        for key,slot in slots:
            prior=old["tensors"][slot]
            v=header[slot];a,b=v["data_offsets"]
            if tuple(v["shape"])!=expected[key] or v["dtype"]!="BF16" or b-a!=2*math.prod(expected[key]) or list(expected[key])!=prior["shape"] or prior["dtype"]!="BF16" or b-a!=prior["bytes"] or transferred+b-a>CAP:raise ValueError("Expert tensor schema drift")
            reader.seek(8+n+a);raw=reader.read(b-a)
            sha=digest(raw)
            if sha!=prior["sha256"]:raise ValueError("Previously verified tensor changed")
            # BF16 payload bits are preserved exactly when expanded to FP32.
            arr=(np.frombuffer(raw,dtype="<u2").astype(np.uint32)<<16).view(np.float32).reshape(expected[key])
            if not np.isfinite(arr).all():raise ValueError("Nonfinite expert weights")
            weights[key]=torch.from_numpy(arr.copy());hashes[key]=sha;transferred+=len(raw)
    if set(weights)!=set(expected):raise ValueError("Incomplete expert")
    return weights,{"repo":item["repo"],"revision":item["revision"],"config_sha256":digest(config_raw),"hidden_size":h,"intermediate_size":m,"weight_sha256":hashes,"bytes_read":transferred}

def probes(hidden):
    import torch
    g=torch.Generator(device="cpu").manual_seed(214748)
    x=torch.randn(16,hidden,generator=g,dtype=torch.float32)
    x=torch.cat([x,torch.zeros(1,hidden),torch.eye(1,hidden),torch.randn(4,hidden,generator=g)*0.01],dim=0)
    cotangent=torch.randn(x.shape,generator=g)
    return x,cotangent

def reference(x,weights):
    import torch.nn.functional as F
    return F.linear(F.silu(F.linear(x,weights["gate_proj.weight"]))*F.linear(x,weights["up_proj.weight"]),weights["down_proj.weight"])

def native_check(weights,meta,x,cotangent):
    import torch
    import transformers
    from transformers.models.glm4_moe.configuration_glm4_moe import Glm4MoeConfig
    from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeMLP
    c=Glm4MoeConfig(hidden_size=meta["hidden_size"],intermediate_size=meta["intermediate_size"],moe_intermediate_size=meta["intermediate_size"],hidden_act="silu")
    module=Glm4MoeMLP(c,intermediate_size=meta["intermediate_size"]).eval().requires_grad_(False)
    module.load_state_dict(weights,strict=True)
    a=x.clone().requires_grad_(True);b=x.clone().requires_grad_(True)
    y=module(a);z=reference(b,weights)
    dy=torch.autograd.grad((y*cotangent).sum(),a)[0];dz=torch.autograd.grad((z*cotangent).sum(),b)[0]
    if not all(torch.isfinite(v).all().item() for v in (y,z,dy,dz)):raise ValueError("Nonfinite forward/backward")
    if not torch.allclose(y,z,atol=1e-5,rtol=1e-5) or not torch.allclose(dy,dz,atol=1e-5,rtol=1e-5):raise ValueError("Native MLP parity failed")
    return y.detach(),dy.detach(),{**meta,"native_class":type(module).__name__,"torch":torch.__version__,"transformers":transformers.__version__,"probe_rows":x.shape[0],"forward_max_abs_error":float((y-z).abs().max()),"input_gradient_max_abs_error":float((dy-dz).abs().max()),"native_expert_mlp_parity":True}

def comparison(a,b):
    import torch
    x=a.flatten().double();y=b.flatten().double()
    den=torch.linalg.vector_norm(x)*torch.linalg.vector_norm(y)
    if den<=0 or not torch.isfinite(den):raise ValueError("Invalid output norm")
    return {"cosine":float(torch.dot(x,y)/den),"relative_l2_vs_first":float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(x)),"exact_equal":bool(torch.equal(x,y))}

def run(prior):
    import torch
    torch.set_num_threads(2)
    prior_path=prior
    prior=json.loads(Path(prior_path).read_text())
    f=[f for f in prior["families"] if f["layer"]==3 and f["expert"]==1 and tuple(s["repo"] for s in f["sources"])==REPOS]
    if len(f)!=1:raise ValueError("Prior expert artifact identity")
    by={r["repo"]:r for r in blueprint()["models"]}
    old={s["repo"]:s for s in f[0]["sources"]}
    with ThreadPoolExecutor(max_workers=2) as ex:
        items=list(ex.map(inventory,[by[n] for n in REPOS]))
        data=list(ex.map(lambda i:source_record(i,old[i["repo"]]),items))
    if data[0][1]["hidden_size"]!=data[1][1]["hidden_size"] or data[0][1]["intermediate_size"]!=data[1][1]["intermediate_size"]:raise ValueError("Expert shape mismatch")
    x,v=probes(data[0][1]["hidden_size"])
    out=[native_check(w,m,x,v) for w,m in data]
    return {"status":"REAL_GLM_NATIVE_EXPERT_FORWARD_BACKWARD_VERIFIED","layer":3,"expert":1,"sources":[a[2] for a in out],"forward_comparison":comparison(out[0][0],out[1][0]),"gradient_comparison":comparison(out[0][1],out[1][1]),"input_sha256":digest(x.numpy().tobytes()),"prior_artifact_sha256":digest(Path(prior_path).read_bytes()),"full_router_graph_verified":False,"common_ancestry_verified":False,"merge_approved":False,"full_checkpoint_constructed":False,"training_performed":False}

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--prior",required=True);a.add_argument("--out",required=True);args=a.parse_args()
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True)
    result=run(args.prior)
    out.write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
