"""Vincent C offline inventory and capacity gates; no model downloads or private access."""
import json
import math
import re
from pathlib import Path

EXPECTED = 27
HEX40 = re.compile(r"[0-9a-f]{40}")
DTYPE_BYTES = {"F64":8,"F32":4,"F16":2,"BF16":2,"I64":8,"I32":4,
               "I16":2,"I8":1,"U8":1,"U16":2,"U32":4,"U64":8,
               "BOOL":1,"F8_E4M3":1,"F8_E5M2":1}

def require(ok, message):
    if not ok:
        raise ValueError(message)

def audit_inventory(data):
    rows = data["models"]
    require(data["schema"] == 1 and data["track"] == "C", "schema")
    require(len(rows) == data["required_model_count"] == EXPECTED, "model count")
    require(len({r["repo"] for r in rows}) == EXPECTED, "duplicate source")
    require([r["order"] for r in rows] == list(range(1, EXPECTED+1)), "order")
    require(all(HEX40.fullmatch(r["revision"]) for r in rows), "revision")
    known = [r["indexed_publisher_bytes"] for r in rows
             if r["indexed_publisher_bytes"] is not None]
    require(all(type(n) is int and n > 0 for n in known), "storage size")
    counts = [r["exact_logical_parameters"] for r in rows
              if r["exact_logical_parameters"] is not None]
    require(all(type(n) is int and n > 0 for n in counts), "parameter count")
    require(all(not r["training_authorized"] or
                (r["license_verified"] and r["full_checkpoint_custody_verified"]
                 and r["exact_logical_parameters"] is not None)
                for r in rows), "unqualified authorization")
    complete = len(counts) == EXPECTED
    all_ready = all(r["training_authorized"] for r in rows)
    return {"source_count": len(rows), "indexed_storage_count":len(known),
            "partial_indexed_storage_bytes":sum(known),
            "complete_indexed_storage_bytes":sum(known) if len(known)==EXPECTED else None,
            "exact_parameter_count":sum(counts) if complete else None,
            "exact_count_verified_models":len(counts),
            "full_training_admitted":all_ready}

def header_inventory(header, payload_bytes):
    """Count physical stored elements, NOT logical neural parameters.

    Input is a decoded safetensors header, not executable publisher code.
    Packed quantized tensors, scales, aliases and tied embeddings require
    independent architecture-aware accounting. No logical count is inferred.
    """
    require(type(payload_bytes) is int and payload_bytes >= 0, "payload size")
    require(isinstance(header, dict), "header")
    spans = []
    elements = 0
    for name, row in header.items():
        if name == "__metadata__":
            continue
        require(isinstance(name, str) and isinstance(row, dict), "tensor record")
        dtype = row.get("dtype")
        require(dtype in DTYPE_BYTES, "unknown dtype")
        shape = row.get("shape")
        require(isinstance(shape, list) and len(shape)<=16 and
                all(type(x) is int and x >= 0 for x in shape), "shape")
        offsets = row.get("data_offsets")
        require(isinstance(offsets,list) and len(offsets)==2 and
                all(type(x) is int for x in offsets), "offsets")
        lo,hi=offsets
        count=math.prod(shape)
        require(0<=lo<=hi<=payload_bytes and hi-lo==count*DTYPE_BYTES[dtype],
                "extent or dtype mismatch")
        spans.append((lo,hi))
        elements+=count
    cursor=0
    for lo,hi in sorted(spans):
        require(lo==cursor, "gap or overlap")
        cursor=hi
    require(cursor==payload_bytes, "incomplete payload")
    return {"physical_elements":elements,"payload_bytes":payload_bytes,
            "logical_parameters":None,"tensor_count":len(spans)}

def capacity(parameters, bytes_per_weight=4, bytes_per_gradient=4, bytes_per_moment=4):
    require(type(parameters) is int and parameters>0, "parameter count")
    require(all(type(n) is int and n>0 for n in
                (bytes_per_weight,bytes_per_gradient,bytes_per_moment)), "dtype sizes")
    return {"weights_bytes":parameters*bytes_per_weight,
            "gradients_bytes":parameters*bytes_per_gradient,
            "two_moments_bytes":parameters*2*bytes_per_moment,
            "weight_gradient_moment_floor_bytes":
              parameters*(bytes_per_weight+bytes_per_gradient+2*bytes_per_moment),
            "activation_and_runtime_overhead_included":False}

if __name__=="__main__":
    root=Path(__file__).resolve().parents[2]
    print(json.dumps(audit_inventory(json.loads((root/"docs/research/vincent-c/source-inventory.json").read_text())),indent=2,sort_keys=True))
