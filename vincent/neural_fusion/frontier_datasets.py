"""Frontier dataset metadata audit and evidence-bound training admission.

Metadata and dataset-card declarations are discovery evidence only. Production
admission requires an independently verified, signed evidence bundle; Boolean
claims supplied by a caller are never sufficient.
"""
import json
import re
import time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import quote, urlparse

REGISTRY=Path(__file__).with_name("frontier_dataset_registry.json")
DOMAINS={"finance","math","reasoning","code","instruction","science"}
SHA=re.compile(r"[a-f0-9]{40}")
SHA256=re.compile(r"[a-f0-9]{64}")
SIGNATURE=re.compile(r"[A-Za-z0-9_-]{80,128}")
PERMITTED_PHASE1={"finance","math","reasoning","code","instruction"}
EVIDENCE_SCHEMA="vincent-dataset-admission-evidence-v1"
BASE_CLAIMS={
    "access_verified",
    "license_reviewed",
    "usage_rights_reviewed",
    "commercial_training_permitted",
    "upstream_provenance_verified",
    "content_integrity_verified",
    "schema_verified",
    "deduplication_audited",
    "contamination_audited",
    "privacy_audited",
    "security_audited",
    "training_suitability_reviewed",
    "evaluation_suitability_reviewed",
    "row_verifier_ready",
}
SOURCE_FIELDS={"url","revision","sha256","reviewer_id","reviewed_at"}
CLAIM_FIELDS={"result","sources"}
ENVELOPE_FIELDS={
    "schema","repo","revision","phase","reviewed_at","expires_at",
    "reviewer_ids","claims","verified_domains","trading_phase_accepted",
    "signature",
}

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
    Both phases remain registered; actual admission requires signed evidence.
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

def _exact_keys(value, keys):
    return isinstance(value,dict) and set(value)==set(keys)

def _valid_source_ref(source, reviewer_ids):
    if not _exact_keys(source,SOURCE_FIELDS):
        return False
    url=source.get("url")
    try:
        parsed=urlparse(url)
    except (TypeError,ValueError):
        return False
    return (
        parsed.scheme=="https" and bool(parsed.netloc) and
        isinstance(source.get("revision"),str) and 1<=len(source["revision"])<=256 and
        isinstance(source.get("sha256"),str) and bool(SHA256.fullmatch(source["sha256"])) and
        source.get("reviewer_id") in reviewer_ids and
        type(source.get("reviewed_at")) is int and source["reviewed_at"]>0
    )

def _valid_signed_envelope(row,evidence,phase,now):
    if not _exact_keys(evidence,ENVELOPE_FIELDS):
        return "HOLD_EVIDENCE_SCHEMA"
    if evidence.get("schema")!=EVIDENCE_SCHEMA or evidence.get("repo")!=row["repo"]:
        return "HOLD_IDENTITY"
    if not isinstance(evidence.get("revision"),str) or not evidence["revision"] or len(evidence["revision"])>256:
        return "HOLD_IDENTITY"
    if evidence.get("phase")!=phase:
        return "HOLD_PHASE_SCOPE"
    reviewed_at=evidence.get("reviewed_at")
    expires_at=evidence.get("expires_at")
    if type(reviewed_at) is not int or type(expires_at) is not int or not (0<reviewed_at<=now<expires_at):
        return "HOLD_EVIDENCE_WINDOW"
    if expires_at-reviewed_at>180*86400:
        return "HOLD_EVIDENCE_WINDOW"
    reviewers=evidence.get("reviewer_ids")
    if (not isinstance(reviewers,list) or len(reviewers)<2 or len(reviewers)>8 or
        any(not isinstance(x,str) or not x or len(x)>128 for x in reviewers) or len(set(reviewers))!=len(reviewers)):
        return "HOLD_INDEPENDENT_REVIEWERS"
    if evidence.get("trading_phase_accepted") not in (True,False):
        return "HOLD_PHASE_SCOPE"
    claims=evidence.get("claims")
    required=BASE_CLAIMS|({"trading_phase_accepted"} if phase==2 else set())
    if not _exact_keys(claims,required):
        return "HOLD_EVIDENCE_CLAIMS"
    for name in required:
        claim=claims[name]
        if not _exact_keys(claim,CLAIM_FIELDS) or claim.get("result")!="PASS":
            return "HOLD_"+name.upper()
        sources=claim.get("sources")
        if not isinstance(sources,list) or not 1<=len(sources)<=32:
            return "HOLD_"+name.upper()+"_EVIDENCE"
        if not all(_valid_source_ref(s,reviewers) for s in sources):
            return "HOLD_"+name.upper()+"_EVIDENCE"
    domains=evidence.get("verified_domains")
    if (not isinstance(domains,list) or not domains or
        any(not isinstance(x,str) or x not in DOMAINS for x in domains) or
        len(set(domains))!=len(domains)):
        return "HOLD_PHASE1_DOMAIN"
    signature=evidence.get("signature")
    if not _exact_keys(signature,{"alg","key_id","value"}) or signature.get("alg")!="Ed25519":
        return "HOLD_EVIDENCE_SIGNATURE"
    if (not isinstance(signature.get("key_id"),str) or not signature["key_id"] or
        len(signature["key_id"])>128 or not isinstance(signature.get("value"),str) or
        not SIGNATURE.fullmatch(signature["value"])):
        return "HOLD_EVIDENCE_SIGNATURE"
    return None

def admission(row,evidence,phase,*,verify_signed_evidence=None,now=None):
    """Return a row-selection gate verdict; never approve a registry entry.

    `verify_signed_evidence` must be wired to the independently managed
    Ed25519 trust store and verify the signature over the complete canonical
    envelope (excluding the signature value itself). It is intentionally
    mandatory: this module contains no embedded reviewer keys and cannot turn
    caller-provided flags into authority. Tests may inject a verifier stub to
    exercise schema/phase logic, but that does not create production trust.
    """
    if phase not in (1,2):
        raise ValueError("Unknown phase")
    if row not in candidates():
        return "HOLD_UNREGISTERED"
    if verify_signed_evidence is None or not callable(verify_signed_evidence):
        return "HOLD_EVIDENCE_VERIFIER_UNAVAILABLE"
    if now is None:
        now=int(time.time())
    if type(now) is not int or now<=0:
        raise ValueError("Invalid evidence clock")
    invalid=_valid_signed_envelope(row,evidence,phase,now)
    if invalid:
        return invalid
    try:
        verified=verify_signed_evidence(evidence)
    except Exception:
        return "HOLD_EVIDENCE_SIGNATURE"
    if verified is not True:
        return "HOLD_EVIDENCE_SIGNATURE"
    if phase==2 and (evidence.get("trading_phase_accepted") is not True or
                     evidence["claims"].get("trading_phase_accepted",{}).get("result")!="PASS"):
        return "HOLD_TRADING_ACCEPTANCE"
    if phase==1 and not PERMITTED_PHASE1.intersection(evidence.get("verified_domains",[])):
        return "HOLD_PHASE1_DOMAIN"
    return "ELIGIBLE_FOR_VERIFIED_ROW_SELECTION"

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--metadata-only",action="store_true")
    args=p.parse_args()
    print(json.dumps(audit_public_metadata() if args.metadata_only else candidates(),indent=2))
