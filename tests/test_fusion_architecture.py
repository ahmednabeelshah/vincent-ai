import itertools
import pytest
import torch
from vincent.neural_fusion.fusion_architecture import blueprint,merge_gate,merge_weights

def evidence():
    return {"revisions":["a"*40,"b"*40],**dict.fromkeys(("common_ancestry_verified","tokenizer_verified","tensor_schema_verified","tensor_semantics_verified","expert_alignment_verified","numeric_format_verified","training_rights_verified","independent_validation_protocol_ready"),True)}

def test_blueprint_full_scope():
    p=blueprint()
    assert len(p["models"])==27 and len(p["datasets"])==29
    assert len(p["pair_screen"])==351
    assert not any('muse-spark' in x['repo'].lower() for x in p['models'])
    assert not p["external_model_routing"] and not p["target_backbone_selected"]
    assert p["standalone_gpt_oss_execution_paused"] and p["general_phase_locked"]
    assert not any(x["direct_merge_authorized"] for x in p["pair_screen"])

def test_actual_tensor_fusion():
    a={"weight":torch.tensor([[1.,3.],[2.,4.]])}
    b={"weight":torch.tensor([[5.,7.],[6.,8.]])}
    fused=merge_weights([a,b],[1,3],evidence())
    assert torch.equal(fused["weight"],torch.tensor([[4.,6.],[5.,7.]]))
    assert torch.equal(a["weight"],torch.tensor([[1.,3.],[2.,4.]]))
    assert torch.equal(fused["weight"]@torch.tensor([1.,2.]),torch.tensor([16.,19.]))

def test_unverified_lineage_and_mismatch_rejected():
    a={"weight":torch.ones((2,2))}
    b={"weight":torch.ones((2,3))}
    with pytest.raises(ValueError): merge_weights([a,b],[1,1],evidence())
    for k,v in evidence().items():
        if v is True:
            e=evidence();e[k]=False
            assert merge_gate(e).startswith("HOLD")
            with pytest.raises(ValueError):merge_weights([a,a],[1,1],e)
