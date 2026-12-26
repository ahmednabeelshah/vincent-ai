# Databricks notebook source
"""Real shape-preserving DS1214/Qwen4 candidate overlays; standard library tensor codec."""
import array, hashlib, json, math, re, struct, uuid
from pathlib import Path
from urllib.request import Request, urlopen

PARENT=Path("/Volumes/workspace/default/vincent_parent_readonly/native_sampled_recovery_v9b")
DEST=Path("/Volumes/workspace/default/vincent_checkpoint_sync")
PARENT_SHA="bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
used=0
BUDGET=64*1024*1024
WIDTH={"BF16":2,"F16":2,"F32":4,"F8_E4M3":1,"F8_E4M3FN":1,"F8_E8M0":1,"U8":1,"I8":1}

def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def digest(raw): return hashlib.sha256(raw).hexdigest()

def decode(raw,dt):
    if dt=="BF16": return [struct.unpack("<f",b"\0\0"+raw[i:i+2])[0] for i in range(0,len(raw),2)]
    if dt in ("F16","F32"): return [v[0] for v in struct.iter_unpack("<e" if dt=="F16" else "<f",raw)]
    if dt in ("F8_E4M3","F8_E4M3FN"):
        return [float("nan") if x&127==127 else (-1 if x&128 else 1)*math.ldexp((x&7)/8+(1 if x&120 else 0),((x>>3)&15)-7 if x&120 else -6) for x in raw]
    if dt=="F8_E8M0": return [float("nan") if x==255 else math.ldexp(1,x-127) for x in raw]
    raise ValueError("unsupported decode "+dt)

def remote_range(base,shard,start,size):
    global used
    if not re.fullmatch(r"model-\d{5}-of-\d{5}\.safetensors",shard) or size<=0 or used+size>BUDGET: raise ValueError("range budget or shard")
    with urlopen(Request(base+shard,headers={"Range":f"bytes={start}-{start+size-1}","Accept-Encoding":"identity"}),timeout=60) as r:
        if r.status!=206 or not re.fullmatch(fr"bytes {start}-{start+size-1}/\d+",r.headers.get("Content-Range","")): raise ValueError(f"strict range rejected {r.status}")
        raw=r.read(size+1)
        if len(raw)!=size: raise ValueError("range length mismatch")
    used+=size
    return raw

def remote_index(base):
    with urlopen(Request(base+"model.safetensors.index.json",headers={"Accept-Encoding":"identity"}),timeout=60) as r:
        if r.status!=200: raise ValueError("index status")
        raw=r.read(16*1024*1024+1)
        if len(raw)>16*1024*1024: raise ValueError("index limit")
    return json.loads(raw)["weight_map"]

def local_header(p):
    with p.open("rb") as f:
        n=struct.unpack("<Q",f.read(8))[0]
        if not 0<n<=8*1024*1024: raise ValueError("header bound")
        return n+8,json.loads(f.read(n))

def local_tensor(p,key):
    offset,meta=local_header(p); t=meta[key]; a,b=t["data_offsets"]
    with p.open("rb") as f:
        f.seek(offset+a); raw=f.read(b-a)
    if len(raw)!=b-a: raise ValueError("truncated tensor")
    return t["shape"],t["dtype"],raw

def quant(values,shape):
    if not all(math.isfinite(x) for x in values) or max(map(abs,values))==0: raise ValueError("nonfinite or zero source")
    width=shape[-1]; rows=shape[0] if len(shape)==2 else 1
    vals=array.array("b"); scales=array.array("f")
    for i in range(rows):
        v=values[i*width:(i+1)*width]; scales.append(max(max(map(abs,v)),1e-8)/127)
        scale=scales[-1]; vals.extend(max(-127,min(127,round(x/scale))) for x in v)
    if struct.pack("=I",1)!=struct.pack("<I",1): raise ValueError("unsupported host endian")
    return vals.tobytes(),scales.tobytes(),[rows]

def write_overlay(p,overlay):
    m={}; offset=0
    for key,(shape,dt,raw) in overlay.items():
        m[key]={"dtype":dt,"shape":shape,"data_offsets":[offset,offset+len(raw)]}; offset+=len(raw)
    hdr=json.dumps(m,separators=(",",":")).encode(); hdr+=b" "*(-len(hdr)%8)
    with p.open("xb") as f:
        f.write(struct.pack("<Q",len(hdr))); f.write(hdr)
        for shape,dt,raw in overlay.values(): f.write(raw)
    for k,v in overlay.items():
        if local_tensor(p,k)!=v: raise ValueError("overlay readback")

def migrate(repo,rev,layer,slot,old_repo,kind,requests_spec):
    base=f"https://huggingface.co/{repo}/resolve/{rev}/"
    wm=remote_index(base); headers={}; overlay={}; records={}
    prefix=f"layers.{layer}.peers.{slot}."
    spec=cfg["layer_peer_specs"][layer][slot]
    if spec["repo"]!=old_repo or spec["kind"]!=kind: raise ValueError("wrong original bank")
    def get(key,rows=None):
        shard=wm[key]
        if shard not in headers:
            n=struct.unpack("<Q",remote_range(base,shard,0,8))[0]
            if not 0<n<=8*1024*1024: raise ValueError("header bound")
            headers[shard]=(n+8,json.loads(remote_range(base,shard,8,n)))
        offset,meta=headers[shard]; t=meta[key]; shape=t["shape"]; dt=t["dtype"]; a,b=t["data_offsets"]
        if b-a!=math.prod(shape)*WIDTH[dt]: raise ValueError("source size")
        full=shape
        if rows:
            start,count=rows
            if len(shape)!=2 or not 0<=start<start+count<=shape[0]: raise ValueError("row bound")
            stride=shape[1]*WIDTH[dt]; a,b=a+start*stride,a+(start+count)*stride; shape=[count,shape[1]]
        raw=remote_range(base,shard,offset+a,b-a)
        return decode(raw,dt),shape,dt,digest(raw),full
    for name,key,rows in requests_spec:
        v,shape,dt,rawhash,full=get(key,rows); rawhashes=[rawhash]
        if dt in ("F8_E4M3","F8_E4M3FN"):
            if not rows: raise ValueError("FP8 rows required")
            scale,ss,sd,sh,_=get(key.removesuffix(".weight")+".scale")
            rawhashes.append(sh)
            if len(ss)!=2 or sd not in ("F8_E8M0","F32","BF16","F16"): raise ValueError("scale encoding")
            br=math.ceil(full[0]/ss[0]); bc=math.ceil(full[1]/ss[1])
            if br not in (32,64,128) or bc not in (32,64,128): raise ValueError("scale block")
            start,count=rows
            v=[x*scale[((start+i//shape[1])//br)*ss[1]+(i%shape[1])//bc] for i,x in enumerate(v)]
        elif dt not in ("BF16","F16","F32"): raise ValueError("unsupported source dtype")
        q,s,ss=quant(v,shape)
        for suffix,sh_,ty,raw in [("_q",shape,"I8",q),("_scale",ss,"F32",s)]:
            k=prefix+name+suffix
            oldshape,olddtype,old=local_tensor(PARENT/index[k],k)
            if (oldshape,olddtype)!=(sh_,ty): raise ValueError("shape or dtype changed")
            if suffix=="_q" and digest(old)==digest(raw): raise ValueError("no physical replacement")
            overlay[k]=(sh_,ty,raw)
            records[k]={"old_sha256":digest(old),"new_sha256":digest(raw),"source":key,"rows":rows,"raw_sha256":rawhashes,"shape":sh_}
    if len(overlay)!=6 or sha(PARENT/"provenance_manifest.json")!=PARENT_SHA: raise ValueError("coverage or parent")
    out=DEST/("candidate-"+repo.split("/")[-1]+"-"+uuid.uuid4().hex)
    out.mkdir()
    p=out/"overlay.safetensors"; write_overlay(p,overlay)
    receipt={"status":"ACTUAL_OVERLAY_VERIFIED","source":repo,"revision":rev,"candidate_path":str(out),"overlay_sha256":sha(p),"parent_sha256":PARENT_SHA,"records":records,"actual_source_coefficients":sum(math.prod(s) for k,(s,dt,raw) in overlay.items() if k.endswith("_q")),"semantic_count_delta":0,"trainable_coefficients_changed":0,"original_checkpoint_writes":0,"promoted":False}
    (out/"receipt.json").write_text(json.dumps(receipt,sort_keys=True))
    if json.loads((out/"receipt.json").read_text())!=json.loads(json.dumps(receipt)): raise ValueError("receipt readback")
    return receipt

assert decode(bytes.fromhex("803f"),"BF16")==[1.0]
assert decode(bytes([0x38,0xb8,0x01]),"F8_E4M3")==[1,-1,2**-9]
assert decode(bytes([127,128]),"F8_E8M0")==[1,2]
assert quant([1.,-1.],[2])[0]==bytes([127,129])
mp=PARENT/"provenance_manifest.json"
if sha(mp)!=PARENT_SHA: raise ValueError("wrong parent")
m=json.loads(mp.read_bytes())
for f,d in {**m["shard_sha256"],"config.json":m["config_sha256"],"model.safetensors.index.json":m["index_sha256"],"tokenizer.json":m["tokenizer_file_sha256"]}.items():
    if Path(f).name!=f or sha(PARENT/f)!=d: raise ValueError("parent verification")
cfg=json.loads((PARENT/"config.json").read_bytes())
index=json.loads((PARENT/"model.safetensors.index.json").read_bytes())["weight_map"]
arms=[
("deepseek-ai/DeepSeek-V4.1-Flash-1214","8108c1f477ea07125394e8be834696f6f9b13cfe",0,6,"deepseek-ai/DeepSeek-V4.1-Flash-1017","norm_spectral",[("base.norm_weight","layers.24.attn_norm.weight",None),("blocks.0.weight","layers.24.attn.indexer.wq_b.weight",(2112,128)),("blocks.1.weight","layers.24.attn.indexer.wq_b.weight",(2240,128))]),
("Qwen/Qwen4-35B-A3B","c93e56b88723044caa5fb44d752795e41f7a0cc8",1,1,"Qwen/Qwen3-VL-235B-A22B-Instruct","matrix_proj",[(name,f"model.language_model.layers.{layer}.linear_attn.out_proj.weight",(start,128)) for name,layer,start in (("base.weight",0,0),("blocks.0.weight",1,128),("blocks.1.weight",2,256))])]
results=[]
for arm in arms:
    try: results.append(migrate(*arm))
    except Exception as exc: results.append({"source":arm[0],"status":"BLOCKED","error_type":type(exc).__name__,"error":str(exc)[:300]})
dbutils.notebook.exit(json.dumps({"status":"PARTIAL_MIGRATION_EXECUTED","results":results,"source_range_bytes":used,"full_four_source_migration":False,"promoted":False},separators=(",",":")))
