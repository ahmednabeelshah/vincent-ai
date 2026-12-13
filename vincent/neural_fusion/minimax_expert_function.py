"""Real MiniMax M2 family expert computation after exact FP8 payload verification.

Compare independent NumPy and PyTorch FP8-to-FP32 paths; native quantized
GPU kernel parity and full model routing are deliberately not asserted.
"""
import argparse, hashlib, json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from .fusion_architecture import blueprint
from .unified_preparation import inventory
from .source_review import get
from .minimax_fp8_scale_audit import REPOS, read_tensor, scaled_matrix
from .native_expert_validation import probes, reference, comparison

ROOT=Path(__file__).parent
PRIOR=ROOT/"minimax_fp8_scale_receipt_2026-12-13.json"
MAPPING={"w1":"gate_proj.weight","w2":"down_proj.weight","w3":"up_proj.weight"}

def torch_scaled(raw,shape,scales):
    import numpy as np
    import torch
    if len(shape)!=2 or not all(type(d) is int and d>0 for d in shape) or len(raw)!=shape[0]*shape[1]:raise ValueError("FP8 schema")
    m,n=shape
    if tuple(scales.shape)!=((m+127)//128,(n+127)//128) or not torch.isfinite(scales).all() or not (scales>0).all():raise ValueError("Scale schema")
    vals=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy()).view(torch.float8_e4m3fn).float().reshape(shape)
    y=vals*scales.repeat_interleave(128,0).repeat_interleave(128,1)[:m,:n]
    if not torch.isfinite(y).all():raise ValueError("Nonfinite FP8")
    return y

def load(item,prior):
    import numpy as np
    import torch
    if item["repo"]!=prior["repo"] or item["revision"]!=prior["revision"]:raise ValueError("Revision drift")
    raw_config=get(item["url"]("config.json"),cap=2*1024*1024)
    cfg=json.loads(raw_config);q=cfg["quantization_config"]
    if cfg["model_type"]!="minimax_m2" or cfg["hidden_act"]!="silu" or q["quant_method"]!="fp8" or q["fmt"]!="float8_e4m3fn" or q["weight_block_size"]!=[128,128]:raise ValueError("Unknown FP8/MLP architecture")
    h,m=cfg["hidden_size"],cfg["intermediate_size"]
    if type(h) is not int or type(m) is not int or not 0<h<=8192 or not 0<m<=8192:raise ValueError("Dimensions")
    a={};b={};hashes={};total=0
    for projection,target in MAPPING.items():
        key="model.layers.0.block_sparse_moe.experts.0."+projection+".weight"
        prev=prior["projections"][key]
        raw,w=read_tensor(item,key);sr,s=read_tensor(item,key+"_scale_inv")
        for observed,expected in ((w,prev["weight"]),(s,prev["scale"])):
            if any(observed[k]!=expected[k] for k in ("sha256","shape","dtype","bytes")):raise ValueError("Prior tensor mismatch")
        if w["dtype"]!="F8_E4M3" or s["dtype"]!="F32" or w["shape"]!=([h,m] if projection=="w2" else [m,h]):raise ValueError("Unexpected projection schema")
        scales=np.frombuffer(sr,dtype="<f4").copy().reshape(s["shape"])
        a[target]=torch.from_numpy(scaled_matrix(raw,w["shape"],scales))
        b[target]=torch_scaled(raw,w["shape"],torch.from_numpy(scales))
        if not torch.equal(a[target],b[target]):raise ValueError("Independent FP8 decoders differ")
        hashes[key]={"weight":w["sha256"],"scale":s["sha256"]};total+=len(raw)+len(sr)
    if total>64*1024*1024:raise ValueError("Transfer cap")
    return a,b,{"repo":item["repo"],"revision":item["revision"],"config_sha256":hashlib.sha256(raw_config).hexdigest(),"hidden_size":h,"intermediate_size":m,"source_bytes":total,"hashes":hashes}

def execute(a,b,x,v):
    import torch
    # Separate torch.nn module path vs functional reference over independently decoded weights.
    class Expert(torch.nn.Module):
        def __init__(self,h,m):
            super().__init__()
            self.gate_proj=torch.nn.Linear(h,m,bias=False)
            self.up_proj=torch.nn.Linear(h,m,bias=False)
            self.down_proj=torch.nn.Linear(m,h,bias=False)
            self.act=torch.nn.SiLU()
        def forward(self,t):
            return self.down_proj(self.act(self.gate_proj(t))*self.up_proj(t))
    h=x.shape[-1];m=a["gate_proj.weight"].shape[0]
    mod=Expert(h,m).eval().requires_grad_(False)
    mod.load_state_dict(b,strict=True)
    u=x.clone().requires_grad_(True);t=x.clone().requires_grad_(True)
    y=reference(u,a);z=mod(t)
    dy=torch.autograd.grad((y*v).sum(),u)[0];dz=torch.autograd.grad((z*v).sum(),t)[0]
    if not all(torch.isfinite(i).all() for i in (y,z,dy,dz)) or not torch.allclose(y,z,atol=1e-5,rtol=1e-5) or not torch.allclose(dy,dz,atol=1e-5,rtol=1e-5):raise ValueError("FP8 decoded expert execution mismatch")
    return y.detach(),dy.detach(),{"independent_fp8_decode_equal":True,"forward_max_abs_error":float((y-z).abs().max()),"input_gradient_max_abs_error":float((dy-dz).abs().max()),"probe_rows":len(x),"native_quantized_kernel_verified":False}

def run():
    import torch
    torch.set_num_threads(2)
    prior=json.loads(PRIOR.read_text());old={x["repo"]:x for x in prior["sources"]}
    by={x["repo"]:x for x in blueprint()["models"]}
    with ThreadPoolExecutor(max_workers=3) as ex:
        items=list(ex.map(inventory,[by[n] for n in REPOS]))
        loaded=list(ex.map(lambda i:load(i,old[i["repo"]]),items))
    if len({(m["hidden_size"],m["intermediate_size"]) for a,b,m in loaded})!=1:raise ValueError("Dimension mismatch")
    x,v=probes(loaded[0][2]["hidden_size"])
    outputs=[]
    for a,b,m in loaded:
        y,dy,metrics=execute(a,b,x,v);outputs.append((y,dy,{**m,**metrics}))
    pairs=[{"sources":[a[2]["repo"],b[2]["repo"]],"forward":comparison(a[0],b[0]),"gradient":comparison(a[1],b[1])} for a,b in combinations(outputs,2)]
    return {"status":"REAL_MINIMAX_FP8_DECODED_EXPERT_FUNCTION_VERIFIED","sources":[z[2] for z in outputs],"pairs":pairs,"torch":torch.__version__,"layer":0,"expert":0,"native_quantized_kernel_verified":False,"full_graph_verified":False,"merge_approved":False,"training_performed":False}

if __name__=="__main__":
    a=argparse.ArgumentParser();a.add_argument("--out",required=True);args=a.parse_args()
    out=Path(args.out);out.parent.mkdir(parents=True,exist_ok=True);r=run();out.write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
