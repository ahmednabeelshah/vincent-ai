"""Scientific eligibility only. Never select from a random fixture or a receipt about connectivity."""
from bootstrap_r3 import HERE
from gates import INV, decide, digest, require, sha64
from attribution import P, B, PAIRS

def select(r1,study,confirmation):
    if not r1 or decide(r1)!="CONFIRM_PEERS" or not study or not confirmation:
        return ()
    require(study.get("parent")==INV["parent"] and study.get("r1")==digest(r1)
            and study.get("restored") is True and study.get("complete") is True
            and study.get("private_graph_verified") is True and study.get("frozen_parity") is True
            and set(study["singles"])==set(B+P)
            and set(study["interactions"])=={a+"+"+b for a,b in PAIRS}
            and set(study["block_identity"])==set(B)
            and len(set(study["block_identity"].values()))==56
            and all(sha64(z) for z in study["block_identity"].values()),"mapping incomplete")
    require(confirmation.get("mapping_sha256")==digest(study)
            and confirmation.get("new_families") is True and confirmation.get("independent") is True
            and sha64(confirmation["signed_record_sha256"]),"unconfirmed effects")
    eligible=[]
    for block in INV["blocks"]:
        key=block["id"]
        p=r1["report"]["omissions"][block["repo"]]
        measured=study["singles"][key]
        replicated=confirmation["blocks"].get(key)
        if (measured["label"]=="useful" and min(measured["logp"])>.002 and measured["losses"]==0
                and p["gain"]>=.05 and p["interval"][0]>0 and p["losses"]==0
                and replicated and replicated["adjusted_lower"]>0 and replicated["losses"]==0):
            eligible.append((-min(measured["logp"]),key))
    # Avoid combining two individually positive effects before a separate joint test.
    return (min(eligible)[1],) if eligible else ()
