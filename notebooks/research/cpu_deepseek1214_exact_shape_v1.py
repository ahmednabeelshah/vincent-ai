# Databricks notebook source
"""Isolated real DeepSeek-1214 replacement overlay for V9B; never promotes."""
import hashlib, json, math, re, struct, uuid
from pathlib import Path
import requests
import torch
from safetensors import safe_open
from safetensors.torch import save_file

PARENT = Path("/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b")
DEST = Path("/Volumes/workspace/default/vincent_checkpoint_sync")
PARENT_SHA = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
REV = "8108c1f477ea07125394e8be834696f6f9b13cfe"
BASE = f"https://huggingface.co/{REPO}/resolve/{REV}/"
PREFIX = "layers.0.peers.6."
S = requests.Session()
BUDGET = 64 * 1024 * 1024
used = 0

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def remote_range(shard, start, size):
    global used
    if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", shard):
        raise ValueError("unexpected shard")
    if size <= 0 or used + size > BUDGET:
        raise ValueError("range budget")
    with S.get(BASE+shard, headers={"Range":f"bytes={start}-{start+size-1}","Accept-Encoding":"identity"}, stream=True, timeout=(15,60)) as r:
        if r.status_code != 206 or not re.fullmatch(fr"bytes {start}-{start+size-1}/\d+",r.headers.get("Content-Range","")):
            raise ValueError(f"strict range rejected {r.status_code}")
        data = r.raw.read(size+1)
        if len(data) != size:
            raise ValueError("range length mismatch")
    used += size
    return data

def bounded_json(name):
    with S.get(BASE+name, stream=True, timeout=(15,60)) as r:
        r.raise_for_status()
        raw = r.raw.read(16*1024*1024+1)
        if len(raw)>16*1024*1024:
            raise ValueError("index limit")
        return json.loads(raw)

headers={}
def tensor(key, rows=None):
    shard=weight_map[key]
    if shard not in headers:
        n=struct.unpack("<Q",remote_range(shard,0,8))[0]
        if n>8*1024*1024 or n<2: raise ValueError("header size")
        headers[shard]=(n+8,json.loads(remote_range(shard,8,n)))
    offset,h=headers[shard]
    meta=h[key]
    shape=meta["shape"]; a,b=meta["data_offsets"]
    dtype=meta["dtype"]
    dtypes={"BF16":torch.bfloat16,"F32":torch.float32,"F16":torch.float16,"F8_E4M3":torch.float8_e4m3fn,"F8_E4M3FN":torch.float8_e4m3fn,"F8_E8M0":torch.uint8,"U8":torch.uint8}
    typ=dtypes[dtype]; width=torch.empty((),dtype=typ).element_size()
    if b-a!=math.prod(shape)*width: raise ValueError("payload size")
    if rows:
        start,count=rows
        if len(shape)!=2 or not 0<=start<start+count<=shape[0]: raise ValueError("row bound")
        stride=shape[1]*width
        a,b=a+start*stride,a+(start+count)*stride
        shape=[count,shape[1]]
    raw=remote_range(shard,offset+a,b-a)
    value=torch.frombuffer(bytearray(raw),dtype=typ).reshape(shape)
    return value,dtype,hashlib.sha256(raw).hexdigest()

def quant(w):
    w=w.float().contiguous()
    if not torch.isfinite(w).all() or not w.abs().max()>0: raise ValueError("invalid source")
    scale=w.abs().amax(dim=1) if w.ndim==2 else w.abs().amax().reshape(1)
    scale=scale.clamp_min(1e-8)/127
    q=(w/(scale[:,None] if w.ndim==2 else scale)).round().clamp(-127,127).to(torch.int8)
    return q.contiguous(),scale.contiguous()

def h(t):
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()

def old_tensor(key):
    with safe_open(str(PARENT/index[key]),framework="pt",device="cpu") as f:
        return f.get_tensor(key)

def apply(name,w,source,raw_hashes):
    q,s=quant(w)
    for suffix,t in [("_q",q),("_scale",s)]:
        k=PREFIX+name+suffix
        old=old_tensor(k)
        if tuple(old.shape)!=tuple(t.shape) or old.dtype!=t.dtype: raise ValueError("shape or dtype changed")
        overlay[k]=t
        records[k]={"old_sha256":h(old),"new_sha256":h(t),"source":source,"raw_sha256":raw_hashes,"shape":list(t.shape)}
    if records[PREFIX+name+"_q"]["old_sha256"]==records[PREFIX+name+"_q"]["new_sha256"]: raise ValueError("no physical replacement")

manifest_path=PARENT/"provenance_manifest.json"
if sha(manifest_path)!=PARENT_SHA: raise ValueError("wrong parent")
manifest=json.loads(manifest_path.read_bytes())
for f,d in {**manifest["shard_sha256"],"config.json":manifest["config_sha256"],"model.safetensors.index.json":manifest["index_sha256"],"tokenizer.json":manifest["tokenizer_file_sha256"]}.items():
    if Path(f).name!=f or sha(PARENT/f)!=d: raise ValueError("parent verification")
cfg=json.loads((PARENT/"config.json").read_bytes())
spec=cfg["layer_peer_specs"][0][6]
if spec["repo"]!="deepseek-ai/DeepSeek-V4.1-Flash-1017" or spec["kind"]!="norm_spectral": raise ValueError("wrong bank")
index=json.loads((PARENT/"model.safetensors.index.json").read_bytes())["weight_map"]
weight_map=bounded_json("model.safetensors.index.json")["weight_map"]
overlay={}; records={}
# Shape-compatible source norm from the same source layer as the existing expansion.
nk="layers.24.attn_norm.weight"
w,dt,raw=tensor(nk)
if dt not in {"BF16","F32","F16"} or tuple(w.shape)!=(5120,): raise ValueError("norm mismatch")
apply("base.norm_weight",w,nk,[raw])
key="layers.24.attn.indexer.wq_b.weight"
sk=key.removesuffix(".weight")+".scale"
for slot,start in enumerate((2112,2240)):
    w,dt,raw=tensor(key,(start,128))
    if tuple(w.shape)!=(128,1280): raise ValueError("source indexer dimension")
    hashes=[raw]
    if dt in {"F8_E4M3","F8_E4M3FN"}:
        scale,sd,sraw=tensor(sk); hashes.append(sraw)
        if sd=="F8_E8M0": scale=torch.pow(2.0,scale.float()-127.0)
        elif sd in {"F32","BF16","F16"}: scale=scale.float()
        else: raise ValueError("unknown scale encoding")
        # Derive exact block shape from full source tensor dimensions.
        shard=weight_map[key]; full=headers[shard][1][key]["shape"]
        if scale.ndim!=2: raise ValueError("scale rank")
        br=math.ceil(full[0]/scale.shape[0]); bc=math.ceil(full[1]/scale.shape[1])
        if br not in (32,64,128) or bc not in (32,64,128): raise ValueError("scale blocks")
        ri=torch.arange(start,start+128)//br; ci=torch.arange(1280)//bc
        w=w.float()*scale[ri[:,None],ci[None,:]]
    elif dt not in {"BF16","F32","F16"}: raise ValueError("unsupported projection")
    apply(f"blocks.{slot}.weight",w,f"{key}[{start}:{start+128}]",hashes)
if len(overlay)!=6 or sum(t.numel() for k,t in overlay.items() if k.endswith("_q"))!=332800: raise ValueError("overlay coverage")
if sha(manifest_path)!=PARENT_SHA: raise ValueError("parent changed")
receipt={"status":"DEEPSEEK_1214_ACTUAL_OVERLAY_VERIFIED","parent_sha256":PARENT_SHA,"source_repo":REPO,"source_revision":REV,"actual_model":True,"source_range_bytes":used,"replaced_source_coefficients":332800,"tensor_records":records,"original_checkpoint_writes":0,"trainable_coefficients_changed":0,"semantic_count_delta":0,"promoted":False,"full_four_source_migration":False}
# Only isolated immutable candidate; no change to a promoted pointer or original.
out=DEST/("candidate-ds1214-exact-shape-"+uuid.uuid4().hex)
out.mkdir()
payload=out/"overlay.safetensors"
save_file(overlay,str(payload))
with safe_open(str(payload),framework="pt",device="cpu") as f:
    if set(f.keys())!=set(overlay) or any(h(f.get_tensor(k))!=h(t) for k,t in overlay.items()): raise ValueError("overlay readback")
receipt["overlay_sha256"]=sha(payload); receipt["candidate_path"]=str(out)
(out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True))
if json.loads((out/"receipt.json").read_text())!=receipt: raise ValueError("receipt readback")
dbutils.notebook.exit(json.dumps(receipt,separators=(",",":")))
