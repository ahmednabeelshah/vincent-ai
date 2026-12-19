# Vendored actual implementation. Source: vincent/neural_fusion/fusion_optimization.py @ research/vincent-unified-native-20261219 (11b6371320d340593e0b06bd3ea1bd15edc9ce4b).
# Original SHA-256: 30366c2ad3bdbc2a05086176f135a4a73bf9e290888fee32852528701ce731e8. Import rewrites: none.
"""Exact deduplication and bounded, restartable tensor fusion primitives.

Only aligned, verified semantic slots may share a tensor in the final model.
Physical storage equality does not prove functional equivalence. Approximate
alignment and pruning require separate measured acceptance; never auto-drop.
"""
import hashlib,json,math,os,tempfile
from pathlib import Path

CHUNK_BYTES=8*1024*1024
VERSION="fusion-exact-v1"

def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def tensor_fingerprint(tensor,semantic_slot,*,chunk_bytes=CHUNK_BYTES):
    import torch
    if not isinstance(semantic_slot,str) or not semantic_slot:
        raise ValueError("Verified semantic slot required")
    if type(chunk_bytes) is not int or chunk_bytes<1:
        raise ValueError("Positive chunk size required")
    if tensor.layout!=torch.strided or tensor.is_quantized or tensor.device.type!="cpu":
        raise ValueError("Use verified CPU strided representation")
    if not tensor.is_contiguous():
        raise ValueError("Explicit reviewed layout conversion required")
    header={"version":VERSION,"slot":semantic_slot,"shape":list(tensor.shape),"dtype":str(tensor.dtype)}
    h=hashlib.sha256(canonical(header)+b"\0")
    raw=tensor.detach().reshape(-1).view(torch.uint8)
    for i in range(0,raw.numel(),chunk_bytes):
        h.update(memoryview(raw[i:i+chunk_bytes].numpy()))
    return h.hexdigest()

def exact_equal(a,b,*,chunk_bytes=CHUNK_BYTES):
    import torch
    if a.shape!=b.shape or a.dtype!=b.dtype:return False
    x=a.detach().reshape(-1).view(torch.uint8);y=b.detach().reshape(-1).view(torch.uint8)
    return all(torch.equal(x[i:i+chunk_bytes],y[i:i+chunk_bytes]) for i in range(0,x.numel(),chunk_bytes))

def deduplicate_slot(tensors,coefficients,semantic_slot):
    """Keep a single tensor per bit-exact content group in this semantic slot.

    Preserve the specified weighted-fusion semantics by aggregating coefficients.
    Distinct source provenance is retained. No automatic near-duplicate removal.
    """
    tensors=list(tensors);coefficients=list(coefficients)
    if not tensors or len(tensors)!=len(coefficients):raise ValueError("Source count mismatch")
    if any(not math.isfinite(w) or w<=0 for w in coefficients):raise ValueError("Invalid coefficient")
    groups={}
    for i,(t,w) in enumerate(zip(tensors,coefficients)):
        key=tensor_fingerprint(t,semantic_slot)
        if key in groups:
            g=groups[key]
            if not exact_equal(g["tensor"],t):raise RuntimeError("Fingerprint collision")
            g["coefficient"]+=w;g["source_indices"].append(i)
        else:groups[key]={"tensor":t,"coefficient":w,"source_indices":[i]}
    return groups

def fused_slot(tensors,coefficients,semantic_slot,*,evidence,chunk_elements=262144):
    """Bounded weighted fusion of one independently aligned slot.

    Reuse exact duplicates without arithmetic, calculate only unique inputs
    when different. Chunked accumulation uses FP64 for FP64 inputs, FP32 else.
    No compressed-format arithmetic; caller must stage verified compatible dtype.
    """
    import torch
    from .fusion_architecture import merge_gate
    if merge_gate(evidence)!="VERIFIED_MERGE_CANDIDATE":raise ValueError("Unverified alignment")
    tensors=list(tensors);coefficients=list(coefficients)
    if len(tensors)!=len(evidence["revisions"]):raise ValueError("Evidence count mismatch")
    if type(chunk_elements) is not int or chunk_elements<1:raise ValueError("Chunk size")
    first=tensors[0]
    if any(t.shape!=first.shape or t.dtype!=first.dtype for t in tensors):raise ValueError("Slot schema mismatch")
    groups=deduplicate_slot(tensors,coefficients,semantic_slot)
    values=list(groups.values())
    if not first.is_floating_point():
        if len(values)!=1:raise ValueError("Discrete state differs")
    else:
        for g in values:
            flat=g["tensor"].detach().reshape(-1)
            for part in flat.split(chunk_elements):
                if not torch.isfinite(part).all().item():raise ValueError("Nonfinite weight")
    if len(values)==1:
        result=first.detach().clone()
    else:
        dtype=torch.float64 if first.dtype==torch.float64 else torch.float32
        total=math.fsum(g["coefficient"] for g in values)
        if not math.isfinite(total):raise ValueError("Coefficient overflow")
        result=torch.empty_like(first)
        flat=result.reshape(-1)
        with torch.no_grad():
            for i in range(0,flat.numel(),chunk_elements):
                end=min(i+chunk_elements,flat.numel())
                acc=torch.zeros(end-i,dtype=dtype)
                for g in values:
                    acc.add_(g["tensor"].detach().reshape(-1)[i:end].to(dtype),alpha=g["coefficient"]/total)
                part=acc.to(first.dtype)
                if not torch.isfinite(part).all().item():raise ValueError("Nonfinite result")
                flat[i:end].copy_(part)
    return result,{"source_count":len(tensors),"unique_count":len(values),"duplicates":len(tensors)-len(values),
                   "groups":[{"fingerprint":k,"source_indices":v["source_indices"],"coefficient":v["coefficient"]} for k,v in groups.items()],
                   "result_fingerprint":tensor_fingerprint(result,semantic_slot)}

def work_key(*,stage,inputs,settings,dependencies=()):
    """Invalidate cached results whenever inputs, settings or dependencies change."""
    return hashlib.sha256(canonical({"version":VERSION,"stage":stage,"inputs":inputs,"settings":settings,"dependencies":list(dependencies)})).hexdigest()

class ReceiptStore:
    """Immutable atomic receipts; caller verifies artifact hashes before reuse."""
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
    def _path(self,key):
        if len(key)!=64 or any(c not in "0123456789abcdef" for c in key):raise ValueError("Bad work key")
        return self.root/(key+".json")
    def commit(self,key,receipt):
        path=self._path(key);data=canonical({"key":key,"receipt":receipt})
        with tempfile.NamedTemporaryFile(dir=self.root,delete=False) as f:
            tmp=Path(f.name);f.write(data);f.flush();os.fsync(f.fileno())
        try:
            try:os.link(tmp,path)
            except FileExistsError:
                if path.read_bytes()!=data:raise RuntimeError("Conflicting immutable receipt")
        finally:tmp.unlink(missing_ok=True)
    def reusable(self,key,verify_artifacts):
        path=self._path(key)
        if not path.is_file():return None
        value=json.loads(path.read_bytes())
        if value.get("key")!=key or verify_artifacts(value["receipt"]) is not True:return None
        return value["receipt"]
