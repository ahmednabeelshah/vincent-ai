from vincent.neural_fusion.source_review import triage

def test_public_license_triage_never_approves_training():
    r={"status":"METADATA_ONLY","gated":False,"private":False,"license_declared":"apache-2.0"}
    assert triage(r)=="REVIEW_UPSTREAM_RIGHTS"
    for lic,expected in [(None,"HOLD_LICENSE_MISSING"),("other","HOLD_CUSTOM_OR_MIXED_TERMS"),("cc-by-nc-sa-4.0","HOLD_NONCOMMERCIAL"),(["mit","cc-by-sa-4.0"],"HOLD_CUSTOM_OR_MIXED_TERMS")]:
        assert triage(dict(r,license_declared=lic))==expected
    assert triage(dict(r,gated="auto"))=="HOLD_ACCESS"
    assert triage(dict(r,status="METADATA_UNAVAILABLE"))=="HOLD_UNAVAILABLE"

def test_full_inventory_retained():
    from vincent.neural_fusion.source_review import model_inventory
    from vincent.neural_fusion.unified_trading import source_plan
    inv=model_inventory()
    assert len(inv)==27
    assert not any('muse-spark' in r['repo'].lower() for r in inv)
    assert sum(r["tier"]=="frontier_registered" for r in inv)==21
    plan=source_plan()
    assert len(plan["source_models"])==21 and len(plan["additional_frontier_models"])==6
    assert len(plan["dataset_sources"])>=29
    assert all(not r["training_approved"] for r in plan["dataset_sources"])

def test_noncommercial_restriction_not_hidden_by_gating():
    assert triage({"status":"METADATA_ONLY","gated":"auto","private":False,"license_declared":"cc-by-nc-sa-4.0"})=="HOLD_NONCOMMERCIAL"
