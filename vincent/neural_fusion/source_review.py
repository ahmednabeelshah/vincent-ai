"""Pinned dataset-card and candidate student metadata preflight. No training."""
import hashlib,json,re
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen,Request
from urllib.error import HTTPError
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).parent
METADATA=ROOT/"frontier_metadata_receipt_2026-12-13.json"
LICENSES={"apache-2.0","mit","cc-by-4.0","bsd-2-clause","bsd-3-clause"}
def model_inventory():
    catalog=json.loads((ROOT/"frontier_first_priority.json").read_text())
    main=catalog["phase1"]["existing_queue_major_models"]
    extra=catalog["phase1"]["additional_major_candidates"]
    rows=[{"repo":r["repo"],"tier":"frontier_registered"} for r in main]
    for r in extra:
        url=r["url"]
        repo=r.get("repo")
        if not repo and url.startswith("https://huggingface.co/"):
            repo=url.removeprefix("https://huggingface.co/")
        rows.append({"repo":repo,"name":r.get("name",repo),"url":url,"tier":"frontier_additional"})
    if len(main)!=21 or len(extra)!=7: raise ValueError("Frontier inventory drift")
    repos=[r["repo"] for r in rows if r.get("repo")]
    if len(repos)!=len(set(repos)): raise ValueError("Duplicate model")
    return rows
def review_inventory_entry(row):
    if not row.get("repo"):
        return {**row,"status":"REPOSITORY_UNRESOLVED","student_selected":False,"trainability_verified":False}
    return {**row,**model_review(row["repo"]),"contribution_verified":False}
CAP=2*1024*1024
def get(url,cap=CAP):
    with urlopen(Request(url,headers={"User-Agent":"Vincent-source-review/1"}),timeout=12) as r:
        raw=r.read(cap+1)
        if len(raw)>cap: raise ValueError("Response cap exceeded")
        return raw
def triage(row):
    if row.get("status")!="METADATA_ONLY": return "HOLD_UNAVAILABLE"
    license=row.get("license_declared")
    if not license: return "HOLD_LICENSE_MISSING"
    licenses=[license] if isinstance(license,str) else license
    if not isinstance(licenses,list) or not all(isinstance(x,str) for x in licenses): return "HOLD_LICENSE_AMBIGUOUS"
    if any("nc-" in x or x.endswith("-nc") for x in licenses): return "HOLD_NONCOMMERCIAL"
    if row.get("gated") is not False or row.get("private") is not False: return "HOLD_ACCESS"
    if not set(licenses)<=LICENSES: return "HOLD_CUSTOM_OR_MIXED_TERMS"
    return "REVIEW_UPSTREAM_RIGHTS"
def card_review(row):
    out={"repo":row["repo"],"revision":row.get("revision"),"license_declared":row.get("license_declared"),"triage":triage(row),"training_approved":False}
    if row.get("status")!="METADATA_ONLY": return out
    try:
        url="https://huggingface.co/datasets/"+quote(row["repo"],safe="/")+"/resolve/"+row["revision"]+"/README.md"
        raw=get(url)
        card=raw.decode("utf-8")
        out.update(card_sha256=hashlib.sha256(raw).hexdigest(),card_bytes=len(raw),card_read=True,
                   mentions_license=bool(re.search(r"licen[sc]e|terms of use",card,re.I)),
                   mentions_upstream=bool(re.search(r"source|provenance|generated|synthetic|teacher",card,re.I)),
                   mentions_evaluation=bool(re.search(r"benchmark|evaluation|contamination|test set",card,re.I)),
                   links_count=len(re.findall(r"https?://",card)))
    except HTTPError as e: out.update(card_read=False,http_status=e.code)
    except Exception as e: out.update(card_read=False,error=type(e).__name__)
    return out
def model_review(repo):
    out={"repo":repo,"student_selected":False,"trainability_verified":False}
    try:
        meta=json.loads(get("https://huggingface.co/api/models/"+quote(repo,safe="/")+"?blobs=true"))
        sha=meta.get("sha","")
        if meta.get("id")!=repo or not re.fullmatch(r"[a-f0-9]{40}",sha): raise ValueError("Identity")
        out.update(revision=sha,gated=meta.get("gated"),private=meta.get("private"),
                   license_declared=(meta.get("cardData") or {}).get("license"))
        config=json.loads(get("https://huggingface.co/"+repo+"/resolve/"+sha+"/config.json"))
        out["architecture"]={k:config.get(k) for k in ("model_type","architectures","quantization_config","num_hidden_layers","num_local_experts","n_routed_experts","num_experts_per_tok")}
        st=[f for f in meta.get("siblings",[]) if f.get("rfilename","").endswith(".safetensors")]
        if st and all(type(f.get("size")) is int for f in st):
            size=sum(f["size"] for f in st)
            out.update(all_repository_weight_bytes=size,all_repository_weight_files=len(st))
            # The publisher can ship duplicate runtime formats (e.g. original/ and Transformers).
            # Count only the root Transformers index's referenced files, not the entire repo.
            by_name={f["rfilename"]:f["size"] for f in st}
            try:
                idx=json.loads(get("https://huggingface.co/"+repo+"/resolve/"+sha+"/model.safetensors.index.json",cap=32*1024*1024))
                names=set(idx["weight_map"].values())
                if not names or any(n not in by_name or n.startswith("/") or ".." in n.split("/") for n in names):
                    raise ValueError("Index names not present in manifest")
                runtime_size=sum(by_name[n] for n in names)
                out.update(publisher_weight_bytes=runtime_size,weight_only_fits_measured_gpu=runtime_size<101975851008,weight_files=len(names),runtime_index_verified=True)
            except (HTTPError,ValueError,KeyError) as e:
                out.update(runtime_index_verified=False,index_error=type(e).__name__)
                if isinstance(e,HTTPError): out["index_http_status"]=e.code
                out["status"]="METADATA_PARTIAL"
                return out
        out["status"]="METADATA_ONLY"
    except HTTPError as e: out.update(status="UNAVAILABLE",http_status=e.code)
    except Exception as e: out.update(status="UNAVAILABLE",error=type(e).__name__)
    return out
def run():
    rows=json.loads(METADATA.read_text())["results"]
    with ThreadPoolExecutor(max_workers=6) as pool:
        cards=list(pool.map(card_review,rows))
        models=list(pool.map(review_inventory_entry,model_inventory()))
    return {"status":"PRELIMINARY_REVIEW_ONLY","cards":cards,"student_candidates":models,"source_scope":"all_21_registered_plus_7_additional"}
if __name__=="__main__":
    print(json.dumps(run(),indent=2))
