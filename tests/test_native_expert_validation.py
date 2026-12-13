import pytest
import torch
from vincent.neural_fusion.native_expert_validation import native_check,probes,comparison

def test_native_forward_backward():
    g=torch.Generator().manual_seed(7)
    weights={"gate_proj.weight":torch.randn(8,16,generator=g)*.1,"up_proj.weight":torch.randn(8,16,generator=g)*.1,"down_proj.weight":torch.randn(16,8,generator=g)*.1}
    x,v=probes(16)
    a,b,r=native_check(weights,{"hidden_size":16,"intermediate_size":8},x,v)
    assert r["native_expert_mlp_parity"] and a.shape==b.shape==x.shape
    assert comparison(a,a)["exact_equal"]
    with pytest.raises((RuntimeError,ValueError)):
        native_check({**weights,"gate_proj.weight":torch.zeros(7,16)},{"hidden_size":16,"intermediate_size":8},x,v)
    with pytest.raises(ValueError):
        native_check({**weights,"gate_proj.weight":torch.full((8,16),float("nan"))},{"hidden_size":16,"intermediate_size":8},x,v)
