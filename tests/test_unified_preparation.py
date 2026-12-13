import pytest,torch
from vincent.neural_fusion.unified_graph import permutation_parity,reorder_experts
from vincent.neural_fusion.unified_preparation import compare_schema

def test_graph_permutation_reference():
    torch.manual_seed(19)
    x=torch.randn(8,5,dtype=torch.float64)
    r=torch.randn(3,5,dtype=torch.float64)
    b=torch.randn(3,dtype=torch.float64)
    w=[torch.randn(5,5,dtype=torch.float64) for _ in range(3)]
    assert permutation_parity(x,r,b,w,[2,0,1])["passed"]
    with pytest.raises(ValueError):reorder_experts(r,b,w,[0,0,2])
def test_manifest_diff_never_authorizes_merge():
    a={"repo":"a","complete":True,"schema":{"x":{"shape":[3],"dtype":"F32","bytes":12},"y":{"shape":[2],"dtype":"F32","bytes":8}}}
    b={"repo":"b","complete":True,"schema":{"x":a["schema"]["x"],"z":a["schema"]["y"]}}
    r=compare_schema(a,b)
    assert r["matching_schema"]==1 and r["only_first"]==r["only_second"]==1
    assert not r["weight_identity_verified"] and not r["merge_approved"]
