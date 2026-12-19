"""Next bounded source-acquisition tranche for the nine peers deferred by V8.

Prepared only: first-read hashes must be verified during real execution.
No training or publication here. Reuse the existing retained-source evidence.
"""
from __future__ import annotations
import hashlib,json,math,re,struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from .all_peer_expansion import retained,index_inventory,load_projection,GLM,M2,KIMI
from .compatibility_probe import HEADER_CAP,parse_header
from .phase1_preflight import BoundedRange
from .source_review import get
from .real_glm_expansion import CFG_SHA as GLM_CFG_SHA
from .kimi_situ_expansion import checked_config
from .kimi_cross_layer_audit import inventory as kimi_inventory
from .kimi_mxfp4_reference import decode as decode_mx
from .minimax_fp8_scale_audit import scaled_matrix
from .minimax_expert_function import torch_scaled
from .vincent_native.rights_and_sources import _decode_safetensors_raw

ROOT=Path(__file__).resolve().parent
MAX_BYTES=64*1024**2
ALTERNATE={"mistralai/Mistral-Large-4-1T-A52B","zai-org/GLM-5"}
DEFERRED=set(GLM)|set(M2)|set(KIMI)|ALTERNATE

def sha(b):return hashlib.sha256(b).hexdigest()

def used_slots(model,repo):
    specs=[s for ss in model.config["layer_peer_specs"] for s in ss if s["repo"]==repo]+model.config["peer_expansion"][repo]
    keys=set()
    for s in specs:
        for k in s["source_hashes"]:
            if k.startswith("rows:"):
                k=k[5:].rsplit(":",2)[0]
            keys.add(k)
        if "source_slot" in s:keys.add(s["source_slot"])
    return keys

def choose_expert(index,used,prefix,expert,components,target_depth):
    """Choose a complete new depth, not merely an unused block ID."""
    used_layers={int(m[1]) for k in used if (m:=re.search(r"layers\.(\d+)\.",k))}
    options=[]
    pat=re.compile(re.escape(prefix)+r"(\d+)\."+re.escape(components[0].format(expert=expert)))
    for key in index:
        m=pat.fullmatch(key)
        if not m:continue
        layer=int(m[1])
        slots=[prefix+str(layer)+"."+c.format(expert=expert) for c in components]
        if layer not in used_layers and all(k in index and k not in used for k in slots):
            options.append((abs(layer-target_depth),layer,slots))
    if not options:raise ValueError("No complete new-depth expert within pinned index")
    _,layer,slots=min(options)
    return layer,slots

def read_exact(item,requirements):
    """Grouped header reads and exact shape/format byte extents, per-source cap."""
    total=0;transferred=0;out={};evidence={}
    by={x["name"]:x["bytes"] for x in item["shards"]};groups={}
    for key in requirements:groups.setdefault(item["index"][key],[]).append(key)
    for shard,slots in groups.items():
        rd=BoundedRange(item["url"](shard),by[shard],cap=8+HEADER_CAP+MAX_BYTES)
        n=struct.unpack("<Q",rd.read(8))[0]
        if not 0<n<=HEADER_CAP:raise ValueError("Header cap")
        raw=rd.read(n);entries=parse_header(raw,by[shard])
        for key in slots:
            shape,dtype,unit=requirements[key];entry=entries[key];a,b=entry["data_offsets"]
            if entry["shape"]!=list(shape) or entry["dtype"]!=dtype or b-a!=math.prod(shape)*unit or b<=a or total+b-a>MAX_BYTES:
                raise ValueError("Unexpected expert tensor schema or source byte cap")
            rd.seek(8+n+a);payload=rd.read(b-a);total+=len(payload);out[key]=payload
            evidence[key]=dict(shard=shard,shape=list(shape),dtype=dtype,sha256=sha(payload),bytes=len(payload),header_sha256=sha(raw))
        transferred+=rd.transferred
    return out,evidence,total,transferred

def spec_and_evidence(row,layer,expert,kind,fmt,h,m,tensors,evidence,total,transferred,cfg_sha,**extra):
    if any(not torch.isfinite(t).all() or not torch.count_nonzero(t) for t in tensors.values()):
        raise ValueError("Invalid decoded expert")
    block=f"layer-{layer}-expert-{expert}"
    spec=dict(repo=row["repo"],revision=row["revision"],kind=kind,block_id=block,in_dim=h,mid_dim=m,out_dim=h,
        quant_format=fmt,source_hashes={k:v["sha256"] for k,v in evidence.items()},rights_category="OWNER_RETAINED_RESEARCH_INVENTORY",**extra)
    proof=dict(repo=row["repo"],revision=row["revision"],block_id=block,kind=kind,source_bytes=total,range_bytes=transferred,
        config_sha256=cfg_sha,source_evidence=evidence,decoded_elements=sum(t.numel() for t in tensors.values()),first_read_tensor_hashes=True)
    return spec,tensors,proof

def glm(row,used):
    repo=row["repo"]
    if row["revision"]!=GLM[repo][0]:raise ValueError("GLM revision")
    item=index_inventory(row);raw=get(item["url"]("config.json"),cap=2*1024**2)
    if sha(raw)!=GLM_CFG_SHA:raise ValueError("GLM config drift")
    c=json.loads(raw)
    if c["model_type"]!="glm4_moe" or c["hidden_act"]!="silu" or c.get("quantization_config"):raise ValueError("GLM semantics")
    h,m=c["hidden_size"],c["moe_intermediate_size"]
    if not (0<h<=8192 and 0<m<=4096 and c["n_routed_experts"]>2):raise ValueError("GLM dimensions")
    components=["mlp.experts.{expert}.gate_proj.weight","mlp.experts.{expert}.up_proj.weight","mlp.experts.{expert}.down_proj.weight"]
    layer,slots=choose_expert(item["index"],used,"model.layers.",2,components,c["num_hidden_layers"]//2)
    shapes=[(m,h),(m,h),(h,m)]
    raw,e,total,tr=read_exact(item,{k:(s,"BF16",2) for k,s in zip(slots,shapes)})
    t={name:_decode_safetensors_raw(raw[k],"BF16",list(s)) for k,s,name in zip(slots,shapes,("gate_proj.weight","up_proj.weight","down_proj.weight"))}
    return spec_and_evidence(row,layer,2,"swiglu_expert","BF16_LOSSLESS_FP32",h,m,t,e,total,tr,GLM_CFG_SHA)

def m2(row,used):
    item=index_inventory(row);config=get(item["url"]("config.json"),cap=2*1024**2);c=json.loads(config);q=c["quantization_config"]
    if c["model_type"]!="minimax_m2" or c["hidden_act"]!="silu" or q["quant_method"]!="fp8" or q["fmt"]!="float8_e4m3fn" or q["weight_block_size"]!=[128,128]:raise ValueError("M2 semantics")
    h,m=c["hidden_size"],c["intermediate_size"]
    if not (0<h<=8192 and 0<m<=8192):raise ValueError("M2 dimensions")
    base=["block_sparse_moe.experts.{expert}."+k+".weight" for k in ("w1","w3","w2")]
    layer,slots=choose_expert(item["index"],used,"model.layers.",1,base+[k+"_scale_inv" for k in base],c["num_hidden_layers"]//2)
    shapes=[(m,h),(m,h),(h,m)];requirements={}
    for k,s in zip(slots[:3],shapes):
        requirements[k]=(s,"F8_E4M3",1)
        requirements[k+"_scale_inv"]=((math.ceil(s[0]/128),math.ceil(s[1]/128)),"F32",4)
    raw,e,total,tr=read_exact(item,requirements);t={}
    for k,s,name in zip(slots[:3],shapes,("gate_proj.weight","up_proj.weight","down_proj.weight")):
        scales=np.frombuffer(raw[k+"_scale_inv"],dtype="<f4").copy().reshape(requirements[k+"_scale_inv"][0])
        a=torch.from_numpy(scaled_matrix(raw[k],s,scales));b=torch_scaled(raw[k],s,torch.from_numpy(scales))
        if not torch.equal(a,b):raise ValueError("FP8 reference parity")
        t[name]=a
    return spec_and_evidence(row,layer,1,"swiglu_expert","FP8_E4M3_BLOCK128_DECODED",h,m,t,e,total,tr,sha(config))

def kimi(row,used):
    repo=row["repo"];r=next(r for r in json.loads((ROOT/"unresolved_recovery_receipt_2026-12-13.json").read_text())["sources"] if r["repo"]==repo)
    if row["revision"]!=r["revision"] or row["revision"]!=KIMI[repo][0]:raise ValueError("Kimi revision")
    item=kimi_inventory(r);config=get(item["url"]("config.json"),cap=2*1024**2);c=checked_config(config,repo)
    h,m=c["routed_expert_hidden_size"],c["moe_intermediate_size"]
    base=["block_sparse_moe.experts.{expert}."+k for k in ("w1","w3","w2")]
    layer,slots=choose_expert(item["index"],used,"language_model.model.layers.",0,[k+".weight_packed" for k in base]+[k+".weight_scale" for k in base],c["num_hidden_layers"]//2)
    shapes=[(m,h),(m,h),(h,m)];requirements={}
    for k,s in zip(slots[:3],shapes):
        requirements[k]=((s[0],s[1]//2),"U8",1)
        requirements[k.removesuffix(".weight_packed")+".weight_scale"]=((s[0],s[1]//32),"U8",1)
    raw,e,total,tr=read_exact(item,requirements);t={}
    for k,s,name in zip(slots[:3],shapes,("gate_proj.weight","up_proj.weight","down_proj.weight")):
        sk=k.removesuffix(".weight_packed")+".weight_scale"
        a=np.frombuffer(raw[k],dtype=np.uint8).reshape(requirements[k][0])
        b=np.frombuffer(raw[sk],dtype=np.uint8).reshape(requirements[sk][0])
        t[name]=torch.from_numpy(decode_mx(a,b).astype("float32"))
    return spec_and_evidence(row,layer,0,"kimi_situ_expert","MXFP4_REFERENCE_DECODED",h,m,t,e,total,tr,sha(config),activation="situ",beta=4.,linear_beta=25.,semantics_verified=False)

def acquire_deferred(parent):
    """Acquire the deferred nine after V8 is actually verified, without prior weight downloads."""
    rows=retained()
    if len(DEFERRED)!=9 or set(parent.peer_ids)!=set(rows) or sum(map(len,parent.config["peer_expansion"].values()))!=47:
        raise ValueError("Expected verified V8 graph")
    audit={r["repo"]:r for r in json.loads((ROOT/"all_candidate_audit_receipt_2026-12-13.json").read_text())["models"]}
    def one(repo):
        used=used_slots(parent,repo);row=rows[repo]
        if repo in GLM:s,t,e=glm(row,used)
        elif repo in M2:s,t,e=m2(row,used)
        elif repo in KIMI:s,t,e=kimi(row,used)
        else:
            prior={**audit[repo],"probes":[*audit[repo].get("probes",[]),*[{"slot":k,"payload_read":True} for k in used]]}
            ss,ww,ee=load_projection(row,prior);s=ss[0];t=ww[(repo,s["block_id"])];e=ee[0]
            if s["source_slot"] in used:raise ValueError("Prior projection repeated")
        if s["block_id"] in {x["block_id"] for x in parent.config["peer_expansion"][repo]}:raise ValueError("Duplicate block")
        return s,t,e
    specs={};weights={};evidence=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for s,t,e in pool.map(one,sorted(DEFERRED)):
            specs[s["repo"]]=[s];weights[(s["repo"],s["block_id"])]=t;evidence.append(e)
    if set(specs)!=DEFERRED:raise ValueError("Incomplete deferred tranche")
    return specs,weights,evidence
