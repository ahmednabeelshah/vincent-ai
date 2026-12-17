"""Full native-network FP32 baseline; independent disposable model only.

Quantization scales are encoding metadata, not additional independent neural
coefficients. RoPE caches are deterministic non-neural buffers. No adapters.
This is a new experimental format; do not use A's frozen-cache/checkpoint loader.
"""
import torch
from torch import nn
from vincent.neural_fusion.vincent_native.alignment_and_compression import dequantize_int8_per_channel
from .inventory import COEFFICIENTS

def _plan(model):
    plan=[]
    for mod in model.modules():
        buffers=dict(mod.named_buffers(recurse=False))
        if not buffers: continue
        quant=[n[:-2] for n in buffers if n.endswith("_q")]
        coefficients=[n for n in buffers if n in COEFFICIENTS]
        for name in quant:
            q=buffers[name+"_q"]; s=buffers.get(name+"_scale")
            if q.dtype!=torch.int8 or s is None or s.dtype!=torch.float32 or hasattr(mod,name) or not getattr(mod,"use_int8",False):
                raise ValueError("quantized weight layout")
            if q.ndim not in (1,2) or tuple(s.shape)!=(q.shape[0] if q.ndim==2 else 1,):
                raise ValueError("quantized scale layout")
        handled={x+y for x in quant for y in ("_q","_scale")}|set(coefficients)
        for name in set(buffers)-handled:
            if name not in ("rope_cos","rope_sin") or name not in mod._non_persistent_buffers_set:
                raise ValueError("unclassified native buffer")
        if any(buffers[n].dtype!=torch.float32 for n in coefficients): raise ValueError("coefficient dtype")
        if quant or coefficients: plan.append((mod,quant,coefficients))
    return plan

def promote_disposable(model):
    """Mutates only a separately restored disposable B graph; never pass A."""
    plan=_plan(model)
    original=sum(p.numel() for p in model.parameters())
    added=0; tensors=0
    for mod,names,coefficients in plan:
        for name in names:
            q=getattr(mod,name+"_q"); s=getattr(mod,name+"_scale")
            weight=dequantize_int8_per_channel(q,s,dtype=torch.float32)
            if not torch.isfinite(weight).all(): raise ValueError("nonfinite decoded weight")
            delattr(mod,name+"_q"); delattr(mod,name+"_scale")
            mod.register_parameter(name,nn.Parameter(weight))
            added+=weight.numel(); tensors+=1
            del q,s,weight
        if names: mod.use_int8=False
        for name in coefficients:
            weight=getattr(mod,name)
            delattr(mod,name)
            mod.register_parameter(name,nn.Parameter(weight))
            added+=weight.numel(); tensors+=1
    model.requires_grad_(True)
    if sum(p.numel() for p in model.parameters())!=original+added or any(not p.requires_grad for p in model.parameters()):
        raise ValueError("incomplete conversion")
    if any(n.endswith("_q") or n.endswith("_scale") for n,_ in model.named_buffers()):
        raise ValueError("frozen quantized remainder")
    model.config=dict(model.config, use_int8_peer_weights=False, experimental_full_network=True)
    model.use_int8=False
    return dict(existing=original,added=added,added_tensors=tensors,total=original+added)
