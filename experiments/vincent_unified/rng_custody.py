"""JSON-only CPU RNG envelope alongside the native Journal metadata.

Default Python, NumPy and torch streams, plus explicitly registered independent
CPU generators. Unregistered sampler/dataset/external randomness is not covered.
The deterministic data schedule and cursor must be bound in user metadata.
"""
import random
from collections.abc import Mapping
import numpy as np
import torch

def encode(value):
    if isinstance(value,np.ndarray):
        if value.dtype.kind not in "ui":raise ValueError("integer RNG state expected")
        return {"array":value.tolist(),"dtype":value.dtype.str}
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,dict):return {k:encode(v) for k,v in value.items()}
    if isinstance(value,(tuple,list)):return [encode(v) for v in value]
    if value is None or type(value) in (int,float,str,bool):return value
    raise ValueError("unsupported RNG state")

def decode(value):
    if isinstance(value,dict):
        if set(value)=={"array","dtype"}:
            dtype=np.dtype(value["dtype"])
            if dtype.kind not in "ui" or dtype.itemsize>8:raise ValueError("RNG array dtype")
            return np.asarray(value["array"],dtype=dtype)
        return {k:decode(v) for k,v in value.items()}
    if isinstance(value,list):return [decode(v) for v in value]
    return value

def torch_state(raw):
    if not isinstance(raw,list) or not raw or not all(type(v) is int and 0<=v<=255 for v in raw):
        raise ValueError("torch RNG bytes")
    return torch.tensor(raw,dtype=torch.uint8)

def py_state(raw):
    version,state,cache=raw
    return version,tuple(state),cache

def validate_registry(registry):
    """Named RNG streams must be independent from each other and globals."""
    if not isinstance(registry, Mapping) or any(type(n) is not str or not n for n in registry):
        raise ValueError("RNG registry schema")
    global_ids={id(random.getstate.__self__), id(torch.default_generator)}
    stream_ids={id(g) for g in registry.values()}
    if len(stream_ids)!=len(registry) or stream_ids & global_ids:
        raise ValueError("aliased RNG registry")

def capture(registry):
    validate_registry(registry)
    streams={}
    for name,g in sorted(registry.items()):
        if not isinstance(name,str) or not name:raise ValueError("stream name")
        if isinstance(g,random.Random):
            streams[name]={"kind":"python","state":encode(g.getstate())}
        elif isinstance(g,np.random.Generator):
            streams[name]={"kind":"numpy","state":encode(g.bit_generator.state)}
        elif isinstance(g,torch.Generator) and g.device.type=="cpu":
            streams[name]={"kind":"torch","state":g.get_state().tolist()}
        else:raise ValueError("unsupported RNG generator")
    return dict(version=1,python=encode(random.getstate()),numpy=encode(np.random.get_state()),
                torch=torch.random.get_rng_state().tolist(),streams=streams)

def restore(doc,registry):
    if set(doc)!={"version","python","numpy","torch","streams"} or doc["version"]!=1:
        raise ValueError("RNG envelope")
    validate_registry(registry)
    if set(doc["streams"])!=set(registry):
        raise ValueError("RNG registry mismatch")
    # Validate with independent generators before touching live global or named state.
    py=py_state(doc["python"]); random.Random().setstate(py)
    legacy=tuple(decode(doc["numpy"])); np.random.RandomState().set_state(legacy)
    cpu=torch_state(doc["torch"]); torch.Generator(device="cpu").set_state(cpu)
    actions=[]
    for name,g in registry.items():
        row=doc["streams"][name]
        if set(row)!={"kind","state"}: raise ValueError("RNG stream schema")
        kind,state=row["kind"],row["state"]
        if kind=="python" and isinstance(g,random.Random):
            state=py_state(state);random.Random().setstate(state)
            actions.append((g.setstate,state))
        elif kind=="numpy" and isinstance(g,np.random.Generator):
            state=decode(state)
            probe=type(g.bit_generator)()
            probe.state=state
            actions.append((setattr,(g.bit_generator,"state",state)))
        elif kind=="torch" and isinstance(g,torch.Generator) and g.device.type=="cpu":
            state=torch_state(state);torch.Generator(device="cpu").set_state(state)
            actions.append((g.set_state,state))
        else:raise ValueError("RNG stream type mismatch")
    random.setstate(py);np.random.set_state(legacy);torch.random.set_rng_state(cpu)
    for setter,state in actions:
        if setter is setattr:setter(*state)
        else:setter(state)

def save(segmented_trainer,journal,metadata,registry,**kwargs):
    """Opt-in metadata wrapper. Preserve the authoritative native save path."""
    return segmented_trainer.save(journal,{"rng_custody_v1":capture(registry),"user":metadata},**kwargs)

def recover(segmented_trainer,journal,registry):
    """Native Journal restores weight/moment/clocks and its own torch global RNG."""
    result=segmented_trainer.restore(journal)
    if result is None:return None
    try:
        doc=result["rng_custody_v1"]
        if not torch.equal(torch_state(doc["torch"]),torch.random.get_rng_state()):
            raise ValueError("native torch RNG envelope mismatch")
        restore(doc,registry)
        return result["user"]
    except BaseException:
        segmented_trainer.bad=True
        raise
