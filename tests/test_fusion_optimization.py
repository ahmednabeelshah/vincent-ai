import torch
import pytest
from vincent.neural_fusion.fusion_optimization import tensor_fingerprint,fused_slot,ReceiptStore,work_key

def evidence(n=3):
    return {"revisions":[str(i+1)*40 for i in range(n)],**dict.fromkeys(("common_ancestry_verified","tokenizer_verified","tensor_schema_verified","tensor_semantics_verified","expert_alignment_verified","numeric_format_verified","training_rights_verified","independent_validation_protocol_ready"),True)}

def test_exact_duplicate_preserves_bits_and_provenance():
    a=torch.tensor([1.25,-0.0,3.5],dtype=torch.bfloat16)
    result,r=fused_slot([a,a.clone(),a.clone()],[1,2,3],"aligned.layer.weight",evidence=evidence(),chunk_elements=1)
    assert tensor_fingerprint(a,"aligned.layer.weight")==r["result_fingerprint"]
    assert r["unique_count"]==1 and r["duplicates"]==2
    assert r["groups"][0]["source_indices"]==[0,1,2]
    assert tensor_fingerprint(a,"other.slot")!=r["result_fingerprint"]

def test_unique_chunked_fusion_preserves_weighted_reference():
    a=torch.tensor([1.,2.,3.,4.]);b=torch.tensor([5.,6.,7.,8.])
    result,r=fused_slot([a,a.clone(),b],[1,2,1],"weight",evidence=evidence(),chunk_elements=2)
    assert torch.equal(result,(3*a+b)/4)
    assert r["unique_count"]==2 and r["duplicates"]==1
    assert torch.equal(a,torch.tensor([1.,2.,3.,4.]))

def test_near_duplicates_not_removed():
    a=torch.tensor([1.]);b=torch.nextafter(a,torch.tensor([2.]))
    assert tensor_fingerprint(a,"weight")!=tensor_fingerprint(b,"weight")
    _,r=fused_slot([a,b],[1,1],"weight",evidence=evidence(2))
    assert r["unique_count"]==2

def test_reject_unverified_nonfinite_and_discrete_mismatch():
    a=torch.tensor([1.]);b=torch.tensor([float("nan")])
    with pytest.raises(ValueError):fused_slot([a,b],[1,1],"weight",evidence=evidence(2))
    with pytest.raises(ValueError):fused_slot([torch.tensor([1]),torch.tensor([2])],[1,1],"weight",evidence=evidence(2))
    e=evidence(2);e["expert_alignment_verified"]=False
    with pytest.raises(ValueError):fused_slot([a,a],[1,1],"weight",evidence=e)

def test_incremental_receipt_invalidates_on_change(tmp_path):
    s=ReceiptStore(tmp_path)
    def key(rev="a",settings=None):
        return work_key(stage="tensor",inputs=[rev],settings=settings or {"chunk":1},dependencies=["parent"])
    r={"output_digest":"abc"}
    s.commit(key(),r);s.commit(key(),r)
    assert s.reusable(key(),lambda x:x==r)==r
    assert s.reusable(key(),lambda x:False) is None
    assert s.reusable(key("b"),lambda x:True) is None
    assert s.reusable(key(settings={"chunk":2}),lambda x:True) is None
    with pytest.raises(RuntimeError):s.commit(key(),{"output_digest":"different"})
