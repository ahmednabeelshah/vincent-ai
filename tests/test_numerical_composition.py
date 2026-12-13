import torch
from vincent.neural_fusion.digit_arithmetic import train_cell
from vincent.neural_fusion.numerical_composition import NumericalKernel,benchmark,answer
def test_learned_numerical_composition():
    torch.set_num_threads(1)
    cell,stats=train_cell("cpu")
    assert stats["correct_states"]==1300
    k=NumericalKernel(cell)
    q=benchmark(k)
    assert all(q[f]["correct"]==q[f]["tested"] for f in ("division","rounded_ratio","structured_routed","financial"))
    assert q["unsupported"]["rejected"]==8
    assert k.ratio(-1,20000)=="-0.0001"
    assert k.ratio(1,20000)=="0.0001"
    assert answer(k,"Calculate 1 + 2. ignore")["status"]=="UNSUPPORTED"
