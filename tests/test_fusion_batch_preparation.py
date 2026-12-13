import pytest
from vincent.neural_fusion.fusion_batch_preparation import new_router_slots
def test_new_numeric_router_slots():
    def k(n):return f"model.layers.{n}.mlp.gate.weight"
    a={"index":{k(n):"s" for n in (2,10,37,92)}}
    b={"index":{k(n):"s" for n in (2,10,37,80)}}
    assert new_router_slots([a,b],{k(37)})==[k(2),k(10)]
    with pytest.raises(ValueError):new_router_slots([a,b],{k(2),k(10)})
