"""Reconcile prior CI evidence artifacts, no new remote model reads."""
import gzip,hashlib,json
from pathlib import Path
from .fusion_architecture import blueprint
from .fusion_optimization import canonical
ROOT=Path(__file__).parent
def sha(raw):return hashlib.sha256(raw).hexdigest()
def run(base):
    p=blueprint();by={x["repo"]:x for x in p["models"]}
    old=json.loads((ROOT/"kimi_full_schema_receipt_2026-12-13.json").read_text())
    schemas=[]
    for source in old["sources"]:
        raw=gzip.decompress((base/"schema"/source["manifest_file"]).read_bytes())
        if sha(raw)!=source["manifest_sha256"]:raise ValueError("Manifest hash drift")
        data=json.loads(raw)
        if data["repo"]!=source["repo"] or data["revision"]!=source["revision"] or not data["complete"] or len(data["schema"])!=source["tensor_count"] or sha(canonical(data["schema"]))!=source["schema_sha256"]:raise ValueError("Schema evidence mismatch")
        schemas.append({"repo":data["repo"],"revision":data["revision"],"tensor_count":len(data["schema"]),"manifest_sha256":sha(raw)})
    terms=json.loads((base/"terms"/"receipt.json").read_text())["sources"]
    if len(terms)!=len(by) or {x["repo"] for x in terms}!=set(by):raise ValueError("Source coverage drift")
    models=[]
    for x in terms:
        if x["revision"]!=by[x["repo"]]["revision"]:raise ValueError("Source revision drift")
        docs=x["documents"];tok=x["tokenizer"]
        models.append({"repo":x["repo"],"revision":x["revision"],"license_declared":x.get("declared_license"),"document_hashes":{k:v["sha256"] for k,v in docs.items() if "sha256" in v},"tokenizer_hashes":{k:v["sha256"] for k,v in tok.items() if "sha256" in v},"unavailable_documents":[k for k,v in docs.items() if "error" in v],"contribution_verified":False})
    kimi=[]
    for x in terms:
        if x["repo"] not in {s["repo"] for s in schemas}:continue
        cfg=x["documents"].get("config.json",{}).get("fields",{})
        docs=x["documents"]
        fmt=[{"file":k,"line":v["line"],"text":v["text"]} for k,d in docs.items() for v in d.get("evidence_lines",[]) if any(t in v["text"].lower() for t in ("mxfp4","fp4","packed","e8m0","quantization"))]
        kimi.append({"repo":x["repo"],"config_fields":{k:v for k,v in cfg.items() if k not in ("architectures",)},"format_evidence":fmt[:12],"native_numeric_format_verified":False})
    return {"status":"PRIOR_ARTIFACTS_RECONCILED","schemas":schemas,"models":models,"kimi_format_evidence":kimi,"source_terms_approved":0,"checkpoint_construction_ready":False}
if __name__=="__main__":
    r=run(Path("prior-evidence"))
    Path("verified-preparation.json").write_text(json.dumps(r,indent=2))
    print(json.dumps({"status":r["status"],"schemas":r["schemas"],"model_count":len(r["models"]),"kimi_format_evidence":r["kimi_format_evidence"],"source_terms_approved":0,"checkpoint_construction_ready":False},indent=2))
