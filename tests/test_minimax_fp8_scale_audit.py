import numpy as np
import pytest
from vincent.neural_fusion.minimax_fp8_scale_audit import decode_e4m3fn,scaled_matrix,select

def test_e4m3fn_reference_values():
    raw=bytes([0,1,8,56,184,126,254,128])
    x=decode_e4m3fn(raw,(8,))
    np.testing.assert_array_equal(x,[0,2**-9,2**-6,1,-1,448,-448,-0.0])
    assert np.signbit(x[-1])
    for bad in (127,255):
        with pytest.raises(ValueError):decode_e4m3fn(bytes([bad]),(1,))

def test_edge_block_scales_and_invalid():
    shape=(129,130);raw=bytes([56])*np.prod(shape)
    s=np.array([[1,2],[3,4]],dtype=np.float32)
    x=scaled_matrix(raw,shape,s)
    assert (x[0,0],x[0,-1],x[-1,0],x[-1,-1])==(1,2,3,4)
    for bad in (np.ones((1,1)),np.array([[0,1],[1,1]]),np.array([[np.nan,1],[1,1]])):
        with pytest.raises(ValueError):scaled_matrix(raw,shape,bad)

def test_new_layer_and_complete_companions():
    keys={}
    for n in (37,3):
        for p in ("gate_proj","up_proj","down_proj"):
            k=f"model.layers.{n}.mlp.experts.0.{p}.weight";keys[k]="s";keys[k+"_scale_inv"]="s"
    out=select([{"index":keys},{"index":keys}])
    assert len(out)==3 and all(".3." in x for x in out)
