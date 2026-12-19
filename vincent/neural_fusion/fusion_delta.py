"""Verified common-ancestor delta candidate, never a cross-architecture merger."""
import math
from .fusion_optimization import deduplicate_slot,tensor_fingerprint,exact_equal
from .fusion_architecture import merge_gate

def fuse_delta(base,tensors,coefficients,slot,*,evidence,chunk_elements=262144):
    import torch
    tensors=list(tensors);coefficients=list(coefficients)
    if merge_gate(evidence)!="VERIFIED_MERGE_CANDIDATE" or evidence.get("ancestor_slot_fingerprint")!=tensor_fingerprint(base,slot):
        raise ValueError("Unverified ancestor or alignment")
    if len(tensors)!=len(evidence["revisions"]) or type(chunk_elements) is not int or chunk_elements<1:raise ValueError("Invalid source or chunk count")
    if not base.is_floating_point() or any(t.shape!=base.shape or t.dtype!=base.dtype for t in tensors):raise ValueError("Floating schema mismatch")
    groups=deduplicate_slot(tensors,coefficients,slot)
    total=math.fsum(g["coefficient"] for g in groups.values())
    if not math.isfinite(total):raise ValueError("Coefficient overflow")
    dtype=torch.float64
    bf=base.detach().reshape(-1);out=torch.empty_like(base);of=out.reshape(-1)
    changed=0;skipped=0
    with torch.no_grad():
        for start in range(0,bf.numel(),chunk_elements):
            end=min(start+chunk_elements,bf.numel())
            b=bf[start:end]
            if not torch.isfinite(b).all().item():raise ValueError("Nonfinite base")
            delta=torch.zeros(end-start,dtype=dtype)
            ref=torch.zeros_like(delta)
            for g in groups.values():
                v=g["tensor"].detach().reshape(-1)[start:end]
                if not torch.isfinite(v).all().item():raise ValueError("Nonfinite source")
                w=g["coefficient"]/total
                ref.add_(v.to(dtype),alpha=w)
                if exact_equal(b,v):skipped+=1;continue
                delta.add_(v.to(dtype)-b.to(dtype),alpha=w);changed+=1
            candidate=(b.to(dtype)+delta).to(base.dtype)
            expected=ref.to(base.dtype)
            # Do not silently accept cancellation/rounding discrepancies.
            # On mismatch use direct high-precision reference for the chunk.
            of[start:end].copy_(candidate if exact_equal(candidate,expected) else expected)
    return out,{"unique_sources":len(groups),"delta_chunks_processed":changed,"unchanged_chunks_skipped":skipped,"reference_checked":True,"result_fingerprint":tensor_fingerprint(out,slot)}
