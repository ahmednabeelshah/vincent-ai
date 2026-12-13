import pytest
from vincent.neural_fusion.frontier_datasets import candidates,metadata_receipt,admission

def test_both_phases_and_unique_registry():
    rows=candidates()
    assert len(rows)>=29
    assert all(r["phases"]==[1,2] and not r["training_approved"] for r in rows)
    assert "nvidia/OpenMathReasoning" in {r["repo"] for r in rows}
    assert "xtools-at/Gemini-4-Hydrogen-Finance-2350x" in {r["repo"] for r in rows}

def test_metadata_does_not_authorize_training():
    repo=candidates()[0]["repo"]
    r=metadata_receipt(repo,{"id":repo,"sha":"a"*40,"cardData":{"license":"mit"}})
    assert not r["training_approved"]
    assert admission(candidates()[0],r,1).startswith("HOLD")
    with pytest.raises(ValueError): metadata_receipt(repo,{"id":"another/repo","sha":"a"*40})

def test_admission_and_phase_lock():
    row=candidates()[0]
    keys=("access_verified","license_reviewed","commercial_training_permitted","upstream_provenance_verified","schema_verified","contamination_audited","privacy_audited","row_verifier_ready")
    e={**dict.fromkeys(keys,True),"repo":row["repo"],"revision":"a"*40,"verified_domains":["math"]}
    assert admission(row,e,1)=="ELIGIBLE_FOR_VERIFIED_ROW_SELECTION"
    assert admission(row,e,2)=="HOLD_TRADING_ACCEPTANCE"
    assert admission(row,dict(e,trading_phase_accepted=True),2)=="ELIGIBLE_FOR_VERIFIED_ROW_SELECTION"
    for k in keys:
        assert admission(row,dict(e,**{k:False}),1).startswith("HOLD")
    assert admission(row,dict(e,verified_domains=["science"]),1)=="HOLD_PHASE1_DOMAIN"
