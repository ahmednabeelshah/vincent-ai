import numpy as np
import pytest
import torch
from vincent.neural_fusion.minimax_expert_function import torch_scaled,execute
from vincent.neural_fusion.minimax_fp8_scale_audit import scaled_matrix
from vincent.neural_fusion.native_expert_validation import probes

def test_exact_finite_fp8_decoders_and_expert():
    raw=bytes([0,1,7,8,56,126,128,129,184,254,1,4,5,6,9,2])
    s=np.array([[.125]],dtype=np.float32)
    assert np.array_equal(torch_scaled(raw,(4,4),torch.from_numpy(s)).numpy(),scaled_matrix(raw,(4,4),s))
    with pytest.raises(ValueError):torch_scaled(bytes([127])*16,(4,4),torch.from_numpy(s))
    g=torch.Generator().manual_seed(17)
    a={"gate_proj.weight":torch.randn(4,4,generator=g)*.1,"up_proj.weight":torch.randn(4,4,generator=g)*.1,"down_proj.weight":torch.randn(4,4,generator=g)*.1}
    x,v=probes(4);y,dy,r=execute(a,a,x,v)
    assert r["forward_max_abs_error"]==0 and r["input_gradient_max_abs_error"]==0
