import pytest
from vincent.neural_fusion.kimi_expert_audit import select,group_keys,compare
from vincent.neural_fusion.active_evidence import build
def test_expert_select_and_companions():
    p="language_model.model.layers.1.block_sparse_moe.experts.0."
    idx={p+k+".weight":"s" for k in ("w1","w2","w3")}
    idx[p+"w1.weight_scale_inv"]="s"
    a={"index":idx}
    assert len(select([a,a],[1])[1])==3
    assert group_keys(a,p+"w1.weight")==[p+"w1.weight",p+"w1.weight_scale_inv"]
    with pytest.raises(ValueError):select([a,{"index":{}}],[1])
def test_dedup_requires_complete_group():
    m={"shape":[1],"dtype":"F32","bytes":4,"complete":True,"sha256":"a"*64}
    a={"weight_groups":{"w":["w","s"]},"tensor_evidence":{"w":m,"s":dict(m,complete=False)}}
    b={"weight_groups":{"w":["w","s"]},"tensor_evidence":{"w":m,"s":m}}
    assert not compare((a,{}),(b,{}))[0]["stored_group_exact_equal"]
def test_active_evidence_no_muse_or_merge_claim():
    e=build()
    assert len(e["models"])==27 and e["pair_count"]==351 and e["datasets_retained"]==29
    assert not any("muse-spark" in x["repo"].lower() or x["merge_approved"] for x in e["models"])


def test_native_packed_layout_requires_scales():
    p="language_model.model.layers.1.block_sparse_moe.experts.0."
    idx={p+w+"."+suffix:"s" for w in ("w1","w2","w3") for suffix in ("weight_packed","weight_scale")}
    a={"index":idx}
    assert len(select([a,a],[1])[1])==3
    assert group_keys(a,p+"w1.weight_packed")==[p+"w1.weight_packed",p+"w1.weight_scale"]
    bad={"index":{k:v for k,v in idx.items() if k!=p+"w2.weight_scale"}}
    with pytest.raises(ValueError):select([a,bad],[1])
