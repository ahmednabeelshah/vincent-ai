from vincent.neural_fusion.cloud_execution import frontier_queue, runtime_plan, fusion_route, GLM_REVISION
import pytest

def test_priority_and_missing_evidence():
    rows=frontier_queue()
    assert len(rows)==21 and rows[0]["revision"]==GLM_REVISION
    assert all(not runtime_plan(r,{}, {})["ready"] for r in rows)
    assert all(runtime_plan(r,{}, {})["source_mirror"] is False for r in rows)

def test_runtime_evidence_and_active_run():
    row=frontier_queue()[0]
    metadata=dict(repo=row["repo"],revision=GLM_REVISION,license_reviewed=True,access_verified=True,required_ram_bytes=100,required_vram_bytes=100,required_scratch_bytes=100)
    capacity=dict(zero_cost_verified=True,databricks_egress_verified=True,runtime_storage_verified=True,compute_available=True,shared_checkpoint_verified=True,active_count=0,ram_bytes=100,vram_bytes=100,scratch_bytes=100)
    assert runtime_plan(row,metadata,capacity)["ready"]
    paid = dict(capacity, zero_cost_verified=False, bounded_cost_authorized=True)
    assert runtime_plan(row,metadata,paid)["ready"]
    assert runtime_plan(row,metadata,paid)["cost_mode"]=="POSSIBLE_CHARGES"
    assert not runtime_plan(row,metadata,dict(paid,bounded_cost_authorized=False))["ready"]
    for key in capacity:
        assert not runtime_plan(row,metadata,{k:v for k,v in capacity.items() if k!=key})["ready"]
    assert not runtime_plan(row,metadata,dict(capacity,active_count=1))["ready"]
    assert not runtime_plan(row,dict(metadata,revision="b"*40),capacity)["ready"]
    with pytest.raises(ValueError):
        runtime_plan({"repo":"unknown"},metadata,capacity)

def test_fusion_routes():
    assert fusion_route(same_lineage=True,tensor_schema_match=True,tokenizer_match=True,license_compatible=True)=="SAME_LINEAGE_FUSION_CANDIDATE"
    assert fusion_route(same_lineage=False,tensor_schema_match=True,tokenizer_match=True,license_compatible=True)=="DISTILLATION_CANDIDATE"
    assert fusion_route(same_lineage=True,tensor_schema_match=True,tokenizer_match=True,license_compatible=False)=="HOLD_LICENSE"
