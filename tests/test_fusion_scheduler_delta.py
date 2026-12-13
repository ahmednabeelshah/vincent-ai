import pytest,torch,threading
from vincent.neural_fusion.fusion_scheduler import Task,execute
from vincent.neural_fusion.fusion_optimization import ReceiptStore,tensor_fingerprint
from vincent.neural_fusion.fusion_delta import fuse_delta
def evidence():
    return {"revisions":["1"*40,"2"*40,"3"*40],**dict.fromkeys(("common_ancestry_verified","tokenizer_verified","tensor_schema_verified","tensor_semantics_verified","expert_alignment_verified","numeric_format_verified","training_rights_verified","independent_validation_protocol_ready"),True)}

def test_scheduler_parallel_dependency_and_resume(tmp_path):
    barrier=threading.Barrier(2,timeout=5)
    def run(d):
        barrier.wait()
        return {"value":2}
    verify=lambda r:r=={"value":2}
    a=Task("a","a",{}, {},(),10,run,verify)
    b=Task("b","b",{}, {},(),10,run,verify)
    c=Task("c","c",{}, {},("a","b"),20,lambda d:{"value":sum(r["value"] for r in d.values())},lambda r:r=={"value":4})
    s=ReceiptStore(tmp_path)
    r=execute([c,b,a],s,max_workers=2,byte_budget=20)
    assert r["executed"]==3 and r["peak_reserved_bytes"]==20
    assert r["receipts"]["c"]=={"value":4}
    r=execute([a,b,c],s,max_workers=2,byte_budget=20)
    assert r["executed"]==0 and r["reused"]==3

def test_cycle_rejected(tmp_path):
    a=Task("a","a",{}, {},("b",),1,None,None)
    b=Task("b","b",{}, {},("a",),1,None,None)
    with pytest.raises(ValueError):execute([a,b],ReceiptStore(tmp_path))

def test_delta_reference_and_ancestor():
    a=torch.tensor([1.,2.,3.,4.]);b=torch.tensor([1.,2.,7.,8.]);c=b.clone()
    e=evidence();e["ancestor_slot_fingerprint"]=tensor_fingerprint(a,"weight")
    out,r=fuse_delta(a,[a,b,c],[2,1,1],"weight",evidence=e,chunk_elements=2)
    assert torch.equal(out,(a+b)/2)
    assert r["unique_sources"]==2 and r["unchanged_chunks_skipped"]==3 and r["delta_chunks_processed"]==1
    with pytest.raises(ValueError):fuse_delta(a+1,[a,b,c],[2,1,1],"weight",evidence=e)
