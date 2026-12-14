"""One bounded, all-peer expansion batch. Every retained source participates.

Complete sampled experts for GLM, MiniMax M2 and Kimi K3 families. Other
architectures contribute genuine, newly sampled rows of a source linear
operator. A projection slice is NOT a native expert or complete model.
No source backbone, remote inference, individual fine-tuning or weight upload.
"""
from __future__ import annotations
import gc
import hashlib
import json
import math
import re
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote

import numpy as np
import torch
from .compatibility_probe import parse_header, HEADER_CAP
from .phase1_preflight import BoundedRange, metadata
from .source_review import get
from .fusion_architecture import blueprint
from .minimax_fp8_scale_audit import read_tensor, scaled_matrix, decode_e4m3fn
from .minimax_expert_function import torch_scaled
from .real_glm_expansion import load_new_expert, PINNED as GLM, PARENT_SHA
from .kimi_situ_expansion import load_blocks, PINNED as KIMI, branch_factory
from .expanded_fusion import install_blocks, verify_expansion, restore_expanded_checkpoint, PeerBlockBank
from .vincent_native.architecture import build_vincent_native_model, save_vincent_checkpoint, load_vincent_checkpoint
from .vincent_native.rights_and_sources import _decode_safetensors_raw, load_all_27_peer_payloads
from .vincent_native.tokenizer import VincentNeutralTokenizer

ROOT=Path(__file__).resolve().parent
M2={"MiniMaxAI/MiniMax-M2","MiniMaxAI/MiniMax-M2.1","MiniMaxAI/MiniMax-M2.5"}
PRIOR_SHA="c93c282cbfc62ca9efea2b2173c45c8b1fb5b6b8336a516e5b99208edf94f646"
CAP=8*1024**2
MAX_ROWS=128
MAX_HEADERS=16
GLM_HASHES={
"zai-org/GLM-4.6": {
"model.layers.3.mlp.experts.2.down_proj.weight":"af09010cd3d3c645e6cc6bbea2f23d56abf9e7ed43279d643112e162968c40c5",
"model.layers.3.mlp.experts.2.gate_proj.weight":"dc002f28a1630f4fd6766422b7e9d6b4a932d6dc8dd3e7e35511c8287eb4acbf",
"model.layers.3.mlp.experts.2.up_proj.weight":"198db56620de05b592ff5c771b227be5c2b21054752652bfc94a986167455365"},
"zai-org/GLM-4.7": {
"model.layers.3.mlp.experts.2.down_proj.weight":"0fbcd3fc7fad8d730d842d09d54de3f07d2e1d4e29962dffd960f462785d85ad",
"model.layers.3.mlp.experts.2.gate_proj.weight":"d7a4b3d1260eb20c4ecc801f82f464aa044d7864a10f38caed0460a129ddde39",
"model.layers.3.mlp.experts.2.up_proj.weight":"7ef92a51fa52b1985115e7e9a772b287cc9f94a976a76d15a8b28765640dd870"}}

def digest(raw):return hashlib.sha256(raw).hexdigest()
def doc(name):return json.loads((ROOT/name).read_text())
def verified_prior(path):
    raw=Path(path).read_bytes()
    if digest(raw)!=PRIOR_SHA:raise ValueError("Prior artifact drift")
    return json.loads(raw)

def retained():
    bp=blueprint()
    rows={r["repo"]:r for r in bp["models"]}
    if len(rows)!=27 or len(bp["datasets"])!=29:raise ValueError("Registered scope drift")
    if any(not re.fullmatch("[0-9a-f]{40}",r["revision"]) for r in rows.values()):raise ValueError("Unpinned source")
    return rows

def index_inventory(row,preferred=None):
    """Pinned metadata/index only, no repeated licensing review or full weight download."""
    repo,rev=row["repo"],row["revision"]
    m=metadata(repo,revision=rev)
    if m.get("gated") is not False or m.get("private") is not False:raise PermissionError("Publisher access changed")
    files={x["rfilename"]:x for x in m["siblings"]}
    def url(name):
        if name.startswith("/") or ".." in name.split("/"):raise ValueError("Invalid source path")
        return "https://huggingface.co/"+repo+"/resolve/"+rev+"/"+quote(name,safe="/")
    names=[x for x in (preferred,"model.safetensors.index.json","consolidated.safetensors.index.json") if x in files]
    names+=sorted(n for n in files if n.endswith(".safetensors.index.json") and n not in names)
    if not names:raise ValueError("No indexed checkpoint")
    for index_file in names[:4]:
        raw=get(url(index_file),cap=128*1024**2)
        idx=json.loads(raw)["weight_map"]
        parent=index_file.rpartition("/")[0]
        idx={k:(v if v in files else parent+"/"+v) for k,v in idx.items()}
        used=set(idx.values())
        if used and used<=files.keys() and all(n.endswith(".safetensors") and type(files[n].get("size")) is int and files[n]["size"]>8 for n in used):
            return dict(repo=repo,revision=rev,index=idx,shards=[dict(name=n,bytes=files[n]["size"]) for n in sorted(used)],url=url,index_sha256=digest(raw),index_file=index_file)
    raise ValueError("No reconciled publisher index")

LINEAR=re.compile(r"(?:^|\.)(?:q_proj|k_proj|v_proj|o_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj|wq|wk|wv|wo|wq_a|wq_b|wkv_a|wkv_b|in_proj|out_proj|gate_proj|up_proj|down_proj|w1|w2|w3|qkv_proj|qkv|query_key_value)\.weight$")
EMBED=re.compile(r"(?:^|\.)(?:embed_tokens|tok_embeddings|word_embeddings|lm_head|output)\.weight$")
def candidates(index,excluded=()):
    """Prefer real attention/MLP projections; vocab matrices are last-resort linear slices."""
    excluded=set(excluded)
    by={}
    for key in sorted(index):
        k=key.lower()
        if key in excluded or any(s in k for s in ("vision","visual","audio","mtp","projector","router","scale","norm")):continue
        if LINEAR.search(k):
            rank=0 if any(s in k for s in ("attn","attention","mixer")) else 1
            if ".experts." in k:rank=2
        elif EMBED.search(k):rank=3
        else:continue
        match=re.search(r"(?:layers|blocks)\.(\d+)\.",k)
        layer=int(match[1]) if match else -1
        # Deterministic middle-depth preference, not a claim of optimality.
        by.setdefault(rank,[]).append((abs(layer-24),key))
    ordered=[]
    # Reserve a slot for vocab matrices rather than spending every request on
    # quantized experts of an unsupported numerical format.
    for rank in (0,1,2,3):
        seen=set()
        for _,key in sorted(by.get(rank,[])):
            shard=index[key]
            if shard not in seen:
                ordered.append((rank,key));seen.add(shard)
            if len(seen)>=(5 if rank==0 else 3 if rank==1 else 3 if rank==2 else 2):break
    return [k for _,k in ordered][:MAX_HEADERS]

def slice_extent(shape,dtype,offsets,key,limit=CAP):
    if dtype not in {"BF16","F16","F32"} or len(shape)!=2:return None
    m,n=shape
    unit=4 if dtype=="F32" else 2
    if type(m) is not int or type(n) is not int or m<16 or n<16 or n>32768:return None
    a,b=offsets
    if b-a!=m*n*unit:raise ValueError("Plain matrix storage schema mismatch")
    rows=min(m,MAX_ROWS,limit//(n*unit))
    if rows<16:return None
    start=int(digest(key.encode())[:8],16)%(m-rows+1)
    return start,rows,a+start*n*unit,rows*n*unit

V41_REPO="deepseek-ai/DeepSeek-V4.1-Flash-1017"
V41_CONFIG_SHA="8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879"

def decode_ue8m0_fp8(raw,shape,scale_raw,scale_shape):
    """Reference E4M3 finite values times E8M0 power-of-two block scales.
    Independent NumPy and Torch E4M3 paths; not publisher quantized kernel parity.
    """
    m,n=shape
    if scale_shape!=((m+31)//32,(n+31)//32):raise ValueError("UE8M0 scale layout mismatch")
    exponent=np.frombuffer(scale_raw,dtype=np.uint8)
    if exponent.size!=math.prod(scale_shape) or np.any(exponent==255):raise ValueError("UE8M0 scale schema")
    scales=np.exp2(exponent.astype(np.float32)-127).reshape(scale_shape)
    factors=np.repeat(np.repeat(scales,32,axis=0),32,axis=1)[:m,:n]
    a=torch.from_numpy(decode_e4m3fn(raw,shape)*factors)
    b=torch.from_numpy(np.frombuffer(raw,dtype=np.uint8).copy()).view(torch.float8_e4m3fn).float().reshape(shape)*torch.from_numpy(factors.copy())
    if not torch.isfinite(a).all() or not torch.equal(a,b):raise ValueError("FP8 UE8M0 decode mismatch")
    return a.contiguous()

def load_projection(row,prior):
    repo,rev=row["repo"],row["revision"]
    excluded={p["slot"] for p in prior.get("probes",[]) if p.get("payload_read")}
    item=index_inventory(row,prior.get("index"))
    sizes={x["name"]:x["bytes"] for x in item["shards"]}
    cache={};attempts=[]
    def header_for(key):
        shard=item["index"][key]
        if shard not in cache:
            if len(cache)>=MAX_HEADERS+4:raise ValueError("Header count cap")
            reader=BoundedRange(item["url"](shard),sizes[shard],cap=8+HEADER_CAP+CAP)
            length=struct.unpack("<Q",reader.read(8))[0]
            if not 0<length<=HEADER_CAP:raise ValueError("Header bound")
            raw=reader.read(length)
            cache[shard]=(reader,length,parse_header(raw,sizes[shard]),digest(raw))
        reader,length,header,header_sha=cache[shard]
        return reader,length,header[key],header_sha,shard
    fp8_config=None
    for key in candidates(item["index"],excluded):
        reader,length,entry,header_sha,shard=header_for(key)
        extent=slice_extent(entry["shape"],entry["dtype"],entry["data_offsets"],key)
        hashes={};extra={};source_bytes=0
        if extent is not None:
            start,n,offset,byte_count=extent
            reader.seek(8+length+offset);raw=reader.read(byte_count)
            tensor=_decode_safetensors_raw(raw,entry["dtype"],[n,entry["shape"][1]])
            source_bytes=len(raw);fmt=entry["dtype"]
        elif repo==V41_REPO and entry["dtype"]=="F8_E4M3" and len(entry["shape"])==2:
            # The pinned V4.1 config uses 32x32 blocks with UE8M0 scales.
            if fp8_config is None:
                cfg_raw=get(item["url"]("config.json"),cap=2*1024**2)
                if digest(cfg_raw)!=V41_CONFIG_SHA:raise ValueError("V4.1 pinned config drift")
                q=json.loads(cfg_raw)["quantization_config"]
                if q.get("quant_method")!="fp8" or q.get("weight_block_size")!=[32,32] or q.get("scale_fmt")!="ue8m0":
                    raise ValueError("Unknown V4.1 FP8 semantics")
                fp8_config=True
            m,width=entry["shape"];a,b=entry["data_offsets"]
            n=min(MAX_ROWS,(m//32)*32,(CAP//max(width,1)//32)*32)
            if n<32 or not 16<=width<=32768 or b-a!=m*width:
                attempts.append({"slot":key,"dtype":entry["dtype"],"reason":"FP8 shape"});continue
            base=key.removesuffix(".weight")
            scale_names=[k for k in dict.fromkeys((key+"_scale_inv",key+"_scale",base+".scale",base+".scale_inv",base+".weight_scale_inv",base+".weight_scale")) if k in item["index"]]
            valid=[]
            for sk in scale_names:
                sr,sl,se,sh,ss=header_for(sk)
                if se["dtype"] in ("U8","F8_E8M0","F8_E8M0FNU") and se["shape"]==[(m+31)//32,(width+31)//32] and se["data_offsets"][1]-se["data_offsets"][0]==math.prod(se["shape"]):
                    valid.append((sk,sr,sl,se,sh,ss))
            if len(valid)!=1:
                attempts.append({"slot":key,"dtype":entry["dtype"],"reason":"scale companion unavailable or ambiguous","scale_candidates":scale_names});continue
            sk,sr,sl,se,sh,ss=valid[0]
            start=32*(int(digest(key.encode())[:8],16)%((m-n)//32+1))
            reader.seek(8+length+a+start*width);raw=reader.read(n*width)
            sw=se["shape"][1];sa=se["data_offsets"][0];sc=n//32
            sr.seek(8+sl+sa+(start//32)*sw);scale=sr.read(sc*sw)
            tensor=decode_ue8m0_fp8(raw,(n,width),scale,(sc,sw))
            source_bytes=len(raw)+len(scale);fmt="FP8_E4M3_UE8M0_BLOCK32_REFERENCE_DECODED"
            scale_id="rows:"+sk+":"+str(start//32)+":"+str(sc)
            hashes[scale_id]=digest(scale)
            extra=dict(scale_slot=sk,scale_shard=ss,scale_sha256=digest(scale),scale_header_sha256=sh,scale_row_start=start//32,scale_row_count=sc)
        else:
            attempts.append({"slot":key,"dtype":entry["dtype"]});continue
        if not torch.count_nonzero(tensor).item():continue
        slot_id="rows:"+key+":"+str(start)+":"+str(n);hashes[slot_id]=digest(raw)
        spec=dict(repo=repo,revision=rev,kind="linear_projection_slice",block_id=slot_id,in_dim=tensor.shape[1],out_dim=n,mid_dim=n,
            source_hashes=hashes,quant_format=fmt,rights_category="OWNER_RETAINED_RESEARCH_INVENTORY",
            source_slot=key,source_shape=entry["shape"],row_start=start,row_count=n,projection_scope="source_linear_rows_not_full_layer")
        evidence=dict(repo=repo,revision=rev,kind=spec["kind"],slot=key,shard=shard,source_shape=entry["shape"],row_start=start,row_count=n,
            source_bytes=source_bytes,decoded_elements=tensor.numel(),sha256=digest(raw),header_sha256=header_sha,index_sha256=item["index_sha256"],first_read_tensor_hashes=True,quant_format=fmt,**extra)
        return [spec],{(repo,slot_id):{"weight":tensor}},[evidence]
    raise ValueError("No compatible nonzero projection within bounded header search: "+repo+" "+str(attempts[:6]))

def load_m2(row,old):
    repo,rev=row["repo"],row["revision"]
    if old["revision"]!=rev:raise ValueError("MiniMax revision drift")
    item=index_inventory(row)
    cfg=json.loads(get(item["url"]("config.json"),cap=2*1024**2));q=cfg["quantization_config"]
    if cfg["model_type"]!="minimax_m2" or cfg["hidden_act"]!="silu" or q["quant_method"]!="fp8" or q["fmt"]!="float8_e4m3fn" or q["weight_block_size"]!=[128,128]:raise ValueError("MiniMax semantics drift")
    h,m=cfg["hidden_size"],cfg["intermediate_size"]
    if not 0<h<=8192 or not 0<m<=8192:raise ValueError("MiniMax dimension bound")
    prefix="model.layers.61.block_sparse_moe.experts.1."
    weights={};hashes={};total=0
    for name,target in (("w1","gate_proj.weight"),("w2","down_proj.weight"),("w3","up_proj.weight")):
        k=prefix+name+".weight";sk=k+"_scale_inv"
        raw,w=read_tensor(item,k);scale,s=read_tensor(item,sk)
        for actual,key in ((w,k),(s,sk)):
            p=old["tensors"][key]
            if any(actual[x]!=p[x] for x in ("sha256","dtype","shape","bytes")):raise ValueError("Prior FP8 payload drift")
            hashes[key]=actual["sha256"]
        if w["dtype"]!="F8_E4M3" or s["dtype"]!="F32" or w["shape"]!=([h,m] if name=="w2" else [m,h]):raise ValueError("MiniMax schema")
        scales=np.frombuffer(scale,dtype="<f4").copy().reshape(s["shape"])
        a=torch.from_numpy(scaled_matrix(raw,w["shape"],scales));b=torch_scaled(raw,w["shape"],torch.from_numpy(scales))
        if not torch.equal(a,b):raise ValueError("MiniMax decoder disagreement")
        weights[target]=a;total+=len(raw)+len(scale)
    if total>64*1024**2:raise ValueError("MiniMax payload cap")
    block="layer-61-expert-1"
    spec=dict(repo=repo,revision=rev,kind="swiglu_expert",block_id=block,in_dim=h,out_dim=h,mid_dim=m,source_hashes=hashes,quant_format="FP8_E4M3_BLOCK128_DECODED",rights_category="OWNER_RETAINED_RESEARCH_INVENTORY")
    return [spec],{(repo,block):weights},[dict(repo=repo,revision=rev,kind="swiglu_expert",source_bytes=total,decoded_elements=sum(t.numel() for t in weights.values()),source_hashes=hashes,prior_hashes_verified=True)]

def load_all_expansions(prior_path):
    rows=retained();prior=verified_prior(prior_path)
    family=next(f for f in prior["families"] if f["layer"]==61 and f["expert"]==1 and {s["repo"] for s in f["sources"]}==M2)
    m2={s["repo"]:s for s in family["sources"]}
    audit={r["repo"]:r for r in doc("all_candidate_audit_receipt_2026-12-13.json")["models"]}
    ks,kw=load_blocks(doc("kimi_expert_receipt_2026-12-13.json"),doc("unresolved_recovery_receipt_2026-12-13.json"))
    specs=dict(ks);weights=dict(kw);evidence=[]
    for repo,ss in ks.items():
        for s in ss:
            w=kw[(repo,s["block_id"])]
            evidence.append(dict(repo=repo,revision=s["revision"],kind=s["kind"],block_id=s["block_id"],source_hashes=s["source_hashes"],
                decoded_elements=sum(t.numel() for t in w.values()),prior_hashes_verified=True,scope="latent expert core"))
    def one(repo):
        if repo in GLM:
            s,w,r=load_new_expert(repo)
            if s["source_hashes"]!=GLM_HASHES[repo]:raise ValueError("Previously verified GLM payload drift")
            return [s],{(repo,s["block_id"]):w},[{**r,"kind":"swiglu_expert","prior_hashes_verified":True}]
        if repo in M2:return load_m2(rows[repo],m2[repo])
        return load_projection(rows[repo],audit[repo])
    # Bound concurrency and retain independent failures without pretending a
    # partially acquired graph is an all-source success.
    missing={}
    todo=sorted(set(rows)-set(KIMI))
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={repo:pool.submit(one,repo) for repo in todo}
        for repo in todo:
            try:
                ss,ww,ee=futures[repo].result()
                specs[repo]=ss;weights.update(ww);evidence.extend(ee)
            except Exception as exc:missing[repo]=type(exc).__name__+": "+str(exc)[:240]
    if missing:raise RuntimeError("ALL_PEER_EXPANSION_INCOMPLETE "+json.dumps(missing,sort_keys=True))
    if set(specs)!=set(rows) or len(specs)!=27:raise ValueError("Incomplete retained peer expansion")
    if set(weights)!={(r,s["block_id"]) for r,ss in specs.items() for s in ss}:raise ValueError("Weight coverage mismatch")
    return specs,weights,evidence

def short_probe(model):
    gen=torch.Generator().manual_seed(4812)
    ids=torch.randint(0,model.vocab_size,(1,8),generator=gen)
    return ids,ids.clone()

def expand(parent,specs,weights):
    if set(parent.peer_ids)!=set(retained()) or set(specs)!=set(parent.peer_ids):raise ValueError("Parent coverage drift")
    candidate=install_blocks(parent,specs,branch_factory,tensors=weights)
    return candidate

def activate(candidate):
    with torch.no_grad():
        for _,p in candidate.iter_peers():
            if isinstance(p,PeerBlockBank):p.gains.fill_(.125)

def save_reload(candidate,tok,out,ids,provenance):
    candidate.eval()
    with torch.no_grad():expected=candidate(ids)["logits"]
    if not torch.isfinite(expected).all():raise ValueError("Nonfinite active candidate")
    m=save_vincent_checkpoint(candidate,tok,out,extra_provenance=provenance)
    restored,rtok,_=restore_expanded_checkpoint(out,max_bytes=1024**3)
    restored.eval()
    with torch.no_grad():
        if not torch.equal(expected,restored(ids)["logits"]):raise ValueError("All-peer checkpoint reload mismatch")
        n=restored.generate(rtok,"Margin?",max_new_tokens=4)["generated_tokens"]
    return dict(reload_exact=True,generated_tokens=n,checkpoint_payload_bytes=m["payload_bytes"],checkpoint_manifest_sha256=digest((Path(out)/"provenance_manifest.json").read_bytes()))

def summarize(specs,evidence):
    return dict(peers_expanded=len(specs),new_blocks=sum(map(len,specs.values())),
        complete_sampled_expert_blocks=sum(s["kind"]!="linear_projection_slice" for ss in specs.values() for s in ss),
        projection_slices=sum(s["kind"]=="linear_projection_slice" for ss in specs.values() for s in ss),
        decoded_elements=sum(e["decoded_elements"] for e in evidence),source_evidence=evidence,full_fusion=False,quality_acceptance=False)

def run_probe(prior_path,out):
    rows=retained()
    # Reconstruct the prior sampled architecture solely because the actual
    # trained checkpoint is private. No repeated training or new backbone.
    rights={"peers":[{"repo":r,"resolution_category":"OWNER_RETAINED_RESEARCH_INVENTORY"} for r in rows]}
    payloads=load_all_27_peer_payloads(Path(prior_path),rights)
    tok=VincentNeutralTokenizer.train(["Net profit is gross profit minus fees.","Margin is collateral required for a position."],num_merges=32)
    parent,_=build_vincent_native_model(payloads,vocab_size=tok.vocab_size,d_model=16,num_heads=2,kv_latent_dim=8,num_layers=3,max_seq_len=64)
    del payloads;gc.collect()
    specs,weights,evidence=load_all_expansions(prior_path)
    candidate=expand(parent,specs,weights)
    del weights;gc.collect()
    ids,labels=short_probe(parent)
    report=verify_expansion(parent,candidate,ids,labels)
    if report["blocks_verified"]!=sum(map(len,specs.values())):raise ValueError("Incomplete functional verification")
    activate(candidate)
    del parent;gc.collect()
    saved=save_reload(candidate,tok,Path(out),ids,{"private_research_only":True,"full_fusion":False,"scope":"reconstructed all-27 sampled CPU graph"})
    return {**report,**summarize(specs,evidence),**saved,"scope":"real all-27 source sampled graph; not trained private V3 parent","trained":False,"promoted":False}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(run_probe(a.prior,a.out),sort_keys=True,allow_nan=False))
