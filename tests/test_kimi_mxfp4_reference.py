import numpy as np
import pytest
from vincent.neural_fusion.kimi_mxfp4_reference import decode
from vincent.neural_fusion.contribution_readiness import run
def test_nibble_order_scale_and_sign():
    x=np.array([[0x21,0xF7]+[0]*14],dtype=np.uint8)
    s=np.array([[128]],dtype=np.uint8)
    out=decode(x,s)
    np.testing.assert_array_equal(out[0,:4],[1,2,12,-12])
    with pytest.raises(ValueError):decode(x,np.array([[255]],dtype=np.uint8))
def test_all_candidates_retained_without_unverified_admission():
    x=run()
    assert len(x["models"])==27 and len(x["datasets"])==29 and x["pair_routes"]==351
    assert not x["checkpoint_ready"] and not any(r["contribution_verified"] for r in x["models"])
