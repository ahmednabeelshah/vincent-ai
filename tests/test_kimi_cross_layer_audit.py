import pytest
from vincent.neural_fusion.kimi_cross_layer_audit import select_new_layers

def test_select_new_layers_numeric_order_and_no_repeat():
    def key(n): return f"language_model.model.layers.{n}.block_sparse_moe.gate.weight"
    a={key(n):"shard" for n in (2,10,51,80)}
    b={key(n):"shard" for n in (2,10,51,90)}
    assert select_new_layers([a,b],key(51))==[key(2),key(10)]
    with pytest.raises(ValueError):select_new_layers([a,{key(51):"shard",key(2):"shard"}],key(51))
