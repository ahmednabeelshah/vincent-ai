"""Frontier dataset metadata audit and training admission, no automatic downloads."""
import json
import re
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import quote

REGISTRY=Path(__file__).with_name("frontier_dataset_registry.json")
DOMAINS={"finance","math","reasoning","code","instruction","science"}
SHA=re.compile(r"[a-f0-9]{40}")
PERMITTED_PHASE1={"finance","math","reasoning","code","instruction"}
def candidates():
    rows=json.loads(REGISTRY.read_text())["datasets"]
    repos=[r["repo"] for r in rows]
    if len(set(repos))!=len(repos) or any(not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",r) for r in repos):
        raise ValueError("Dataset identity collision")
    if any(r["phases"]!=[1,2] or not set(r["domains"])<=DOMAINS for r in rows):
        raise ValueError("Phase or domain policy drift")
    return rows

def registered_primary_phases():
    """Use the owner's declared domain inventory, never filename substrings.
    Primary target phase is scheduling metadata, not proof of row eligibility.
    Both phases remain registered; actual admission requires existing gates.
    """
    return {r["repo"]:1 if "finance" in r["domains"] else 2 for r in candidates()}

def metadata_receipt(repo, info):
    if info.get("id")!=repo or not SHA.fullmatch(str(info.get("sha",""))):
        raise ValueError("Publisher metadata identity mismatch")
    card=info.get("cardData") or {}
    return {"repo":repo,"revision":info["sha"],"gated":info.get("gated"),"private":info.get("private"),
            "license_declared":card.get("license"),"file_count":len(info.get("siblings") or []),
            "status":"METADATA_ONLY","training_approved":False}

def audit_public_metadata():
    results=[]
    for row in candidates():
        repo=row["repo"]
        try:
            with urlopen(Request("https://huggingface.co/api/datasets/"+quote(repo,safe="/"),headers={"Accept":"application/json","User-Agent":"Vincent-dataset-metadata-audit/1"}),timeout=8) as r:
                raw=r.read(2*1024*1024+1)
                if len(raw)>2*1024*1024: raise ValueError("Metadata exceeds limit")
            results.append(metadata_receipt(repo,json.loads(raw)))
        except Exception as e:
            results.append({"repo":repo,"status":"METADATA_UNAVAILABLE","error":type(e).__name__,"training_approved":False})
    return results

def admission(row, evidence, phase):
    if phase not in (1,2): raise ValueError("Unknown phase")
    if row not in candidates(): return "HOLD_UNREGISTERED"
    if phase==2 and evidence.get("trading_phase_accepted") is not True:
        return "HOLD_TRADING_ACCEPTANCE"
    if evidence.get("repo")!=row["repo"] or not SHA.fullmatch(str(evidence.get("revision",""))):
        return "HOLD_IDENTITY"
    for key in ("access_verified","license_reviewed","commercial_training_permitted","upstream_provenance_verified","schema_verified","contamination_audited","privacy_audited"):
        if evidence.get(key) is not True:
            return "HOLD_"+key.upper()
    if evidence.get("row_verifier_ready") is not True:
        return "HOLD_ROW_VERIFIER"
    if phase==1 and not PERMITTED_PHASE1.intersection(evidence.get("verified_domains",[])):
        return "HOLD_PHASE1_DOMAIN"
    return "ELIGIBLE_FOR_VERIFIED_ROW_SELECTION"

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--metadata-only",action="store_true")
    args=p.parse_args()
    print(json.dumps(audit_public_metadata() if args.metadata_only else candidates(),indent=2))
