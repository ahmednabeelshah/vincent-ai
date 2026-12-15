"""Read-only private V10 checkpoint verification and bounded streaming restore.

The original manifest and marker are mandatory. No pickle or arbitrary code loading.
Only local files in the explicitly supplied private directory are read.
"""
import hashlib
import json
import math
import struct
from pathlib import Path

V10_MANIFEST="482adcf4a2c7d661bea4b181df4b62d0df9288f9cffd938bd182b5c6335e3566"
V10_BYTES=839101659
CAP=1024**3
DTYPES={"F32":("float32",4),"F16":("float16",2),"BF16":("bfloat16",2),
        "I8":("int8",1),"U8":("uint8",1),"I16":("int16",2),"I32":("int32",4),
        "I64":("int64",8),"F64":("float64",8),"BOOL":("bool",1)}

def unique(pairs):
    out={}
    for k,v in pairs:
        if k in out: raise ValueError("Duplicate JSON key")
        out[k]=v
    return out

def read_json(path,limit=8*1024**2):
    if path.is_symlink() or not path.is_file() or path.stat().st_size>limit:
        raise ValueError("Invalid JSON member")
    return json.loads(path.read_bytes(),object_pairs_hook=unique)

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024**2),b""):h.update(b)
    return h.hexdigest()

def member(root,name):
    if not isinstance(name,str) or Path(name).name!=name or name in ("",".",".."):
        raise ValueError("Invalid member name")
    p=root/name
    if p.is_symlink() or not p.is_file():raise ValueError("Missing or invalid member")
    return p

def header(path):
    with path.open("rb") as f:
        raw=f.read(8)
        if len(raw)!=8:raise ValueError("Short shard")
        n=struct.unpack("<Q",raw)[0]
        if not 2<=n<=8*1024**2 or n+8>path.stat().st_size:raise ValueError("Invalid tensor header")
        entries=json.loads(f.read(n),object_pairs_hook=unique)
    entries.pop("__metadata__",None)
    ranges=[]
    for key,e in entries.items():
        dtype=e["dtype"]; shape=e["shape"]; a,b=e["data_offsets"]
        if dtype not in DTYPES or any(type(d) is not int or d<0 for d in shape):
            raise ValueError("Unsupported tensor metadata")
        if type(a) is not int or type(b) is not int or a<0 or b<a or b-a!=math.prod(shape)*DTYPES[dtype][1]:
            raise ValueError("Invalid tensor extent")
        ranges.append((a,b))
    cursor=0
    for a,b in sorted(ranges):
        if a!=cursor:raise ValueError("Overlapping or gapped tensor data")
        cursor=b
    if cursor!=path.stat().st_size-8-n:raise ValueError("Tensor file size mismatch")
    return entries,8+n

def inventory(root,expected=V10_MANIFEST,expected_bytes=V10_BYTES):
    root=Path(root)
    if root.is_symlink() or not root.is_dir():raise ValueError("Invalid checkpoint directory")
    manifest=read_json(member(root,"provenance_manifest.json"))
    marker=read_json(member(root,"VINCent_COMPLETE.json"))
    if (sha(root/"provenance_manifest.json")!=expected or marker.get("manifest_sha256")!=expected
        or marker.get("status")!="PRIVATE_CHECKPOINT_READBACK_VERIFIED"
        or marker.get("public_distribution") is not False
        or manifest.get("source_backbone") is not None
        or manifest.get("schema")!="vincent-native-heterogeneous-lm-v1"):
        raise ValueError("Checkpoint identity mismatch")
    files={**manifest["shard_sha256"],"config.json":manifest["config_sha256"],
           "model.safetensors.index.json":manifest["index_sha256"],"tokenizer.json":manifest["tokenizer_file_sha256"],
           "provenance_manifest.json":expected}
    if files!=marker.get("files"):raise ValueError("Marker inventory mismatch")
    total=0
    for name,h in files.items():
        p=member(root,name);total+=p.stat().st_size
        if total>CAP or sha(p)!=h:raise ValueError("Checkpoint checksum or size mismatch")
    if total!=marker["bytes"] or total!=expected_bytes:raise ValueError("Checkpoint byte count mismatch")
    index=read_json(root/"model.safetensors.index.json")["weight_map"]
    seen={}
    for name in manifest["shard_sha256"]:
        entries,_=header(root/name)
        for key,e in entries.items():
            if key in seen or index.get(key)!=name:raise ValueError("Shard/index mismatch")
            seen[key]=e
    if set(seen)!=set(index) or len(seen)!=manifest["tensor_count"]:raise ValueError("Incomplete checkpoint")
    config=read_json(root/"config.json")
    peers=[p["repo"] for layer in config["layer_peer_specs"] for p in layer]
    if peers!=manifest["peer_ids"] or len(peers)!=manifest["peer_count"]:raise ValueError("Peer inventory mismatch")
    blocks=sum(map(len,config.get("peer_expansion",{}).values()))
    if expected==V10_MANIFEST and (len(peers)!=27 or blocks!=56):raise ValueError("V10 graph inventory mismatch")
    return dict(bytes=total,tensors=len(seen),peers=len(peers),blocks=blocks,
                max_tensor_bytes=max((e["data_offsets"][1]-e["data_offsets"][0] for e in seen.values()),default=0),
                manifest=expected),config,manifest

def restore(root,expected=V10_MANIFEST,expected_bytes=V10_BYTES):
    import torch
    from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM
    from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
    from vincent.neural_fusion.expanded_fusion import install_blocks
    from vincent.fusion_research.quant_adapters import unified_branch_factory
    from vincent.neural_fusion.kimi_situ_expansion import branch_factory
    info,config,manifest=inventory(root,expected,expected_bytes)
    root=Path(root)
    specs=config.pop("peer_expansion")
    factory=unified_branch_factory if any(s["kind"] in ("clamped_swiglu_expert","mamba2_ssm_block","mla_latent_block")
                                           for ss in specs.values() for s in ss) else branch_factory
    model=install_blocks(VincentNativeLM(config),specs,factory)
    target=model.state_dict()
    seen=set()
    # One tensor at a time instead of a second full checkpoint-sized state dict.
    with torch.no_grad():
        for name in manifest["shard_sha256"]:
            p=member(root,name)
            if sha(p)!=manifest["shard_sha256"][name]:raise ValueError("Shard changed during restore")
            entries,base=header(p)
            with p.open("rb") as f:
                for k,e in entries.items():
                    dtype=getattr(torch,DTYPES[e["dtype"]][0]); a,b=e["data_offsets"]
                    if k not in target or k in seen or tuple(e["shape"])!=tuple(target[k].shape) or dtype!=target[k].dtype:
                        raise ValueError("Tensor shape/dtype mismatch")
                    if b>a:
                        f.seek(base+a); raw=bytearray(f.read(b-a))
                        if len(raw)!=b-a:raise ValueError("Short tensor")
                        t=torch.frombuffer(raw,dtype=dtype).reshape(e["shape"])
                        target[k].copy_(t)
                        del t,raw
                    seen.add(k)
    if seen!=set(target):raise ValueError("Missing model tensors")
    model.eval()
    tok=VincentNeutralTokenizer.load(root/"tokenizer.json")
    return model,tok,info
