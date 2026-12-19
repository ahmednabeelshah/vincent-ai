"""Read-only inventory of the pinned native checkpoint. No weight values in reports."""
import json, math, struct
from pathlib import Path

TRAINABLE_A=73586059
COEFFICIENTS={"decay_logits","skip_d"}
def classify(items):
    q=0; scales=0; fp=0; coeff=0; q_count=0; coeff_count=0; fp_count=0
    for name,(dtype,shape) in items.items():
        n=math.prod(shape)
        if not n or any(type(x) is not int or x<=0 for x in shape):
            raise ValueError("invalid tensor shape")
        if name.endswith("_q"):
            stem=name[:-2]; scale=items.get(stem+"_scale")
            if dtype!="I8" or len(shape) not in (1,2) or scale!=("F32",(shape[0] if len(shape)==2 else 1,)):
                raise ValueError("invalid quantization pair")
            q+=n; q_count+=1
        elif name.endswith("_scale") and name[:-6]+"_q" in items:
            if dtype!="F32": raise ValueError("invalid scale")
            scales+=n
        elif name.rsplit(".",1)[-1] in COEFFICIENTS:
            if dtype!="F32": raise ValueError("invalid coefficient")
            coeff+=n; coeff_count+=1
        elif dtype=="F32":
            fp+=n; fp_count+=1
        else: raise ValueError("unclassified state")
    total=fp+q+coeff
    return dict(existing_float_elements=fp,existing_float_tensors=fp_count,
                int8_neural_elements=q,int8_neural_tensors=q_count,
                frozen_float_coefficients=coeff,frozen_float_tensors=coeff_count,
                quantization_scale_elements=scales,full_network_elements=total,
                fp32_weight_bytes=4*total,fp32_weight_gradient_bytes=8*total,
                fp32_adam_weight_gradient_moments_bytes=16*total,
                fp32_sgd_weight_gradient_momentum_bytes=12*total,
                bf16_weight_gradient_bytes=4*total,
                serialized_payload_bytes=4*(fp+coeff+scales)+q)

def read_headers(root):
    root=Path(root)
    manifest=json.loads((root/"provenance_manifest.json").read_text())
    index=json.loads((root/"model.safetensors.index.json").read_text())["weight_map"]
    items={}
    for shard in manifest["shard_sha256"]:
        if Path(shard).name!=shard: raise ValueError("bad shard")
        path=root/shard
        with path.open("rb") as f:
            size=struct.unpack("<Q",f.read(8))[0]
            if not 0<size<=4*1024**2: raise ValueError("header bound")
            header=json.loads(f.read(size))
        for name,v in header.items():
            if name=="__metadata__": continue
            if name in items or index.get(name)!=shard: raise ValueError("index")
            dtype=v["dtype"]; shape=tuple(v["shape"]); a,b=v["data_offsets"]
            width={"I8":1,"F32":4}.get(dtype)
            if width is None or a<0 or b-a!=math.prod(shape)*width or b>path.stat().st_size-8-size:
                raise ValueError("tensor extent")
            items[name]=(dtype,shape)
    if set(items)!=set(index) or len(items)!=manifest["tensor_count"]: raise ValueError("missing tensor")
    result=classify(items)
    if result["existing_float_elements"]!=TRAINABLE_A or result["existing_float_tensors"]!=395 or result["serialized_payload_bytes"]!=manifest["payload_bytes"]:
        raise ValueError("original inventory mismatch")
    if manifest["peer_count"]!=27: raise ValueError("bank count")
    return result
