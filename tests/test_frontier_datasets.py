import copy
import pytest

from vincent.neural_fusion.frontier_datasets import (
    BASE_CLAIMS,
    candidates,
    metadata_receipt,
    admission,
)

def signed_envelope(row, phase=1, *, now=1_800_000_000):
    reviewers=["independent-reviewer-a","independent-reviewer-b"]
    claim_names=BASE_CLAIMS | ({"trading_phase_accepted"} if phase==2 else set())
    claims={}
    for name in claim_names:
        claims[name]={
            "result":"PASS",
            "sources":[{
                "url":"https://example.org/evidence/"+name,
                "revision":"immutable-review-snapshot-v1",
                "sha256":"a"*64,
                "reviewer_id":reviewers[0],
                "reviewed_at":now-60,
            }],
        }
    return {
        "schema":"vincent-dataset-admission-evidence-v1",
        "repo":row["repo"],
        "revision":"immutable-dataset-revision-v1",
        "phase":phase,
        "reviewed_at":now-60,
        "expires_at":now+3600,
        "reviewer_ids":reviewers,
        "claims":claims,
        "verified_domains":["math"],
        "trading_phase_accepted":phase==2,
        "signature":{"alg":"Ed25519","key_id":"test-only-trust-root","value":"A"*86},
    }

def test_both_phases_and_unique_registry():
    rows=candidates()
    assert len(rows)==29
    assert all(r["phases"]==[1,2] and not r["training_approved"] for r in rows)
    assert "nvidia/OpenMathReasoning" in {r["repo"] for r in rows}
    assert "xtools-at/Gemini-4-Hydrogen-Finance-2350x" in {r["repo"] for r in rows}

def test_metadata_does_not_authorize_training():
    row=candidates()[0]
    receipt=metadata_receipt(row["repo"],{"id":row["repo"],"sha":"a"*40,"cardData":{"license":"mit"}})
    assert not receipt["training_approved"]
    assert admission(row,receipt,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_EVIDENCE_SCHEMA"
    assert admission(row,receipt,1)=="HOLD_EVIDENCE_VERIFIER_UNAVAILABLE"
    with pytest.raises(ValueError):
        metadata_receipt(row["repo"],{"id":"another/repo","sha":"a"*40})

def test_bare_boolean_claims_never_authorize_admission():
    row=candidates()[0]
    bare={**dict.fromkeys(BASE_CLAIMS,True),"repo":row["repo"],"revision":"a"*40,"verified_domains":["math"]}
    assert admission(row,bare,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_EVIDENCE_SCHEMA"

def test_signed_envelope_is_validated_and_verifier_is_mandatory():
    row=candidates()[0]
    envelope=signed_envelope(row)
    assert admission(row,envelope,1,now=1_800_000_000)=="HOLD_EVIDENCE_VERIFIER_UNAVAILABLE"
    assert admission(row,envelope,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="ELIGIBLE_FOR_VERIFIED_ROW_SELECTION"
    assert admission(row,envelope,1,verify_signed_evidence=lambda _:False,now=1_800_000_000)=="HOLD_EVIDENCE_SIGNATURE"

def test_every_criterion_needs_a_pass_and_a_hashed_immutable_source():
    row=candidates()[0]
    envelope=signed_envelope(row)
    for key in BASE_CLAIMS:
        broken=copy.deepcopy(envelope)
        broken["claims"][key]["result"]="HOLD"
        assert admission(row,broken,1,verify_signed_evidence=lambda _:True,now=1_800_000_000).startswith("HOLD_")
        broken=copy.deepcopy(envelope)
        broken["claims"][key]["sources"][0]["sha256"]="not-a-hash"
        assert admission(row,broken,1,verify_signed_evidence=lambda _:True,now=1_800_000_000).endswith("_EVIDENCE")

def test_reviewer_independence_evidence_window_and_source_identity():
    row=candidates()[0]
    envelope=signed_envelope(row)
    one_reviewer=copy.deepcopy(envelope)
    one_reviewer["reviewer_ids"]=["independent-reviewer-a"]
    assert admission(row,one_reviewer,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_INDEPENDENT_REVIEWERS"
    expired=copy.deepcopy(envelope)
    expired["expires_at"]=1_799_999_999
    assert admission(row,expired,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_EVIDENCE_WINDOW"
    wrong_repo=copy.deepcopy(envelope)
    wrong_repo["repo"]="another/repo"
    assert admission(row,wrong_repo,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_IDENTITY"
    broken_url=copy.deepcopy(envelope)
    broken_url["claims"]["license_reviewed"]["sources"][0]["url"]="http://example.org/license"
    assert admission(row,broken_url,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_LICENSE_REVIEWED_EVIDENCE"

def test_phase_2_requires_its_own_trade_acceptance_evidence():
    row=candidates()[0]
    envelope=signed_envelope(row,phase=2)
    assert admission(row,envelope,2,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="ELIGIBLE_FOR_VERIFIED_ROW_SELECTION"
    no_acceptance=copy.deepcopy(envelope)
    no_acceptance["trading_phase_accepted"]=False
    assert admission(row,no_acceptance,2,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_TRADING_ACCEPTANCE"
    wrong_phase=copy.deepcopy(envelope)
    wrong_phase["phase"]=1
    assert admission(row,wrong_phase,2,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_PHASE_SCOPE"

def test_phase_1_domain_gate_remains_strict():
    row=candidates()[0]
    envelope=signed_envelope(row)
    envelope["verified_domains"]=["science"]
    assert admission(row,envelope,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_PHASE1_DOMAIN"

def test_extended_integrity_rights_and_suitability_claims_are_mandatory():
    required = {
        "usage_rights_reviewed",
        "content_integrity_verified",
        "deduplication_audited",
        "security_audited",
        "training_suitability_reviewed",
        "evaluation_suitability_reviewed",
    }
    assert required <= BASE_CLAIMS
    row = candidates()[0]
    envelope = signed_envelope(row)
    for name in required:
        broken = copy.deepcopy(envelope)
        del broken["claims"][name]
        assert admission(
            row, broken, 1,
            verify_signed_evidence=lambda _: True,
            now=1_800_000_000,
        ) == "HOLD_EVIDENCE_CLAIMS"


def test_unknown_dataset_is_not_admitted():
    row=dict(candidates()[0],repo="unknown/dataset")
    envelope=signed_envelope(row)
    assert admission(row,envelope,1,verify_signed_evidence=lambda _:True,now=1_800_000_000)=="HOLD_UNREGISTERED"
