"""Reconcile prior immutable bounded evidence into active-only coverage; no network."""
import hashlib,json
from pathlib import Path
from .fusion_architecture import blueprint
ROOT=Path(__file__).parent
def build(root=ROOT):
    p=blueprint()
    names={x["repo"] for x in p["models"]}
    old={};digests={}
    for name in ("all_candidate_audit_receipt_2026-12-13.json","unresolved_recovery_receipt_2026-12-13.json"):
        raw=(root/name).read_bytes();digests[name]=hashlib.sha256(raw).hexdigest()
        data=json.loads(raw)
        for row in data.get("models",data.get("sources",[])):
            if row["repo"] in names and row["status"] in ("BOUNDED_PAYLOAD_VERIFIED","REUSED_REAL_ROUTER_AND_EXPERT_EVIDENCE"):
                old[row["repo"]]=row
    active=[]
    for row in p["models"]:
        evidence=old.get(row["repo"])
        if not evidence or evidence.get("revision")!=row["revision"]:raise ValueError("Active evidence missing or revision mismatch: "+row["repo"])
        active.append({"repo":row["repo"],"revision":row["revision"],"evidence_status":evidence["status"],"actual_bounded_weight_evidence":True,"full_checkpoint_verified":False,"merge_approved":False})
    pairs=p["pair_screen"]
    if len(pairs)!=len(active)*(len(active)-1)//2:raise ValueError("Pair count")
    return {"status":"ACTIVE_EVIDENCE_RECONCILED","models":active,"pair_count":len(pairs),"datasets_retained":len(p["datasets"]),"prior_receipt_sha256":digests,"full_fusion_ready":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(build(),indent=2))
