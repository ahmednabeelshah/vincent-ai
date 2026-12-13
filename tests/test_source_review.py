from vincent.neural_fusion.source_review import triage

def test_public_license_triage_never_approves_training():
    r={"status":"METADATA_ONLY","gated":False,"private":False,"license_declared":"apache-2.0"}
    assert triage(r)=="REVIEW_UPSTREAM_RIGHTS"
    for lic,expected in [(None,"HOLD_LICENSE_MISSING"),("other","HOLD_CUSTOM_OR_MIXED_TERMS"),("cc-by-nc-sa-4.0","HOLD_NONCOMMERCIAL"),(["mit","cc-by-sa-4.0"],"HOLD_CUSTOM_OR_MIXED_TERMS")]:
        assert triage(dict(r,license_declared=lic))==expected
    assert triage(dict(r,gated="auto"))=="HOLD_ACCESS"
    assert triage(dict(r,status="METADATA_UNAVAILABLE"))=="HOLD_UNAVAILABLE"
