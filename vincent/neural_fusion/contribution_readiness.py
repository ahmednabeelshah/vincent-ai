"""Conservative source and dataset readiness ledger derived from existing evidence."""
import json
from pathlib import Path
from .fusion_architecture import blueprint
ROOT=Path(__file__).parent
def run():
    p=blueprint()
    t=json.loads((ROOT/"active_source_terms_summary_2026-12-13.json").read_text())
    by={x["repo"]:x for x in t["sources"]}
    models=[]
    for m in p["models"]:
        row=by[m["repo"]]
        models.append({"repo":m["repo"],"revision":m["revision"],"license_declared":row.get("declared_license"),"source_documents_inspected":row["status"]=="PINNED_SOURCE_DOCUMENT_EVIDENCE","contribution_verified":False,"outstanding":["pinned_terms_and_lineage_review","native_numeric_and_graph_alignment_or_verified_distillation","independent_acceptance"]})
    d=json.loads((ROOT/"dataset_evidence_receipt_2026-12-13.json").read_text())
    ds={x["repo"]:x for x in d["sources"]}
    datasets=[{"repo":x["repo"],"phases":x["phases"],"evidence_status":ds[x["repo"]]["status"],"training_approved":False} for x in p["datasets"]]
    return {"status":"CONTRIBUTION_READINESS_LEDGER","models":models,"datasets":datasets,"pair_routes":len(p["pair_screen"]),"checkpoint_ready":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
