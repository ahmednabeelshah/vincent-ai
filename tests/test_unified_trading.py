import hashlib
import pytest
from vincent.neural_fusion.unified_trading import source_plan, contribution_route, accept_teacher_response

def test_single_student_and_21_sources():
    p=source_plan()
    assert len(p["source_models"])==21
    assert p["target"]=="single_standalone_student_checkpoint"
    assert not p["student_selected"] and not p["individual_finetuning_required"]
    assert p["prior_teacher"]["training_frozen"] and p["general_phase_locked"]
    assert not any(r["contribution_verified"] for r in p["source_models"])

def test_license_identity_validation_and_route():
    e=dict(repo="test/model",revision="a"*40,license_reviewed=True,training_use_permitted=True,
           independent_validation_passed=True,checkpoint_access_verified=True,
           same_lineage=True,tensor_schema_match=True,tokenizer_match=True)
    assert contribution_route(e)=="SAME_LINEAGE_FUSION_CANDIDATE"
    assert contribution_route(dict(e,tokenizer_match=False))=="HOLD_TEACHER_OUTPUTS"
    assert contribution_route(dict(e,tokenizer_match=False,verified_training_outputs_available=True))=="RESPONSE_DISTILLATION_CANDIDATE"
    for field in ("license_reviewed","training_use_permitted","independent_validation_passed"):
        assert contribution_route(dict(e,**{field:False})).startswith("HOLD")
    assert contribution_route(dict(e,revision="main"))=="HOLD_IDENTITY"

def test_teacher_rejection():
    e=dict(repo="test/model",revision="a"*40,license_reviewed=True,training_use_permitted=True,
           independent_validation_passed=True,verified_training_outputs_available=True)
    h=hashlib.sha256(b"training prompt").hexdigest()
    params=dict(prompt="training prompt",response="verified response",source=e,
                independent_verifier=lambda p,r: True,training_prompt_hashes={h},excluded_prompt_hashes=set())
    assert accept_teacher_response(**params)["split"]=="train"
    for patch in ({"excluded_prompt_hashes":{h}},{"training_prompt_hashes":set()},{"independent_verifier":lambda p,r:False}):
        with pytest.raises(ValueError): accept_teacher_response(**dict(params,**patch))
