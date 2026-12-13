"""Consolidated training-entry preflight. No provider calls or implicit training."""
import argparse,collections,hashlib,json
from pathlib import Path
from .fusion_architecture import blueprint
from .active_evidence import build as active_evidence
from .build_trading_corpus import build,normalized,digest
from .unified_trading import PINNED_COMMIT
ROOT=Path(__file__).parent
HOLDOUTS=("corpus_v1/validation.jsonl","corpus_v1/test.jsonl","real_v2/validation.jsonl","real_v2/test.jsonl","eval/frozen_validation_v1/items.jsonl","eval/frozen_test_v1/items.jsonl")
def reference_corpus(root,out):
    out.mkdir(parents=True,exist_ok=True)
    baseline=out/"reference-candidates.jsonl"
    result=build(root,baseline)
    excluded=set();counts={}
    for rel in HOLDOUTS:
        path=root/"data/quant"/rel;n=0
        for line in path.open(encoding="utf-8"):
            row=json.loads(line);item=row.get("item",row)
            if not isinstance(item,dict) or not isinstance(item.get("prompt"),str):raise ValueError("Unknown held-out schema: "+rel)
            excluded.add(digest(normalized(item["prompt"])));n+=1
        if not n:raise ValueError("Empty held-out split")
        counts[rel]={"rows":n,"sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
    keep=out/"reference-exact-clean.jsonl";h=hashlib.sha256();kept=0;removed=0;types=collections.Counter()
    with keep.open("xb") as f:
        for line in baseline.open("rb"):
            row=json.loads(line)
            if row["id"] in excluded:removed+=1;continue
            f.write(line);h.update(line);kept+=1;types[row["provenance"]["source_kind"]]+=1
    if not kept or kept+removed!=result["output_rows"]:raise ValueError("Corpus reconciliation")
    baseline.unlink()
    return {"status":"REFERENCE_CORPUS_EXACT_SPLIT_CHECKED","source_commit":PINNED_COMMIT,"build":result,"holdouts":counts,"exact_overlap_quarantined":removed,"retained_rows":kept,"retained_source_counts":dict(types),"sha256":h.hexdigest(),"semantic_and_temporal_leakage_verified":False,"external_datasets_admitted":0,"training_performed":False}
def readiness():
    p=blueprint();active=active_evidence()
    d=json.loads((ROOT/"contribution_readiness_receipt_2026-12-13.json").read_text())
    if len(active["models"])!=27 or len(d["models"])!=27 or len(d["datasets"])!=29:raise ValueError("Scope drift")
    schema=json.loads((ROOT/"unified_preparation_receipt_2026-12-13.json").read_text())
    kimi=json.loads((ROOT/"kimi_full_schema_receipt_2026-12-13.json").read_text())
    pairs=schema["pairs"]+[kimi["comparison"]]
    return {"status":"CHECKPOINT_ENTRY_EVIDENCE","models":len(p["models"]),"datasets":len(p["datasets"]),"pair_routes":dict(collections.Counter(x["route"] for x in p["pair_screen"])),"full_family_schema_pairs":pairs,"direct_merge_approved":sum(x["direct_merge_authorized"] for x in p["pair_screen"]),"contributions_verified":sum(x["contribution_verified"] for x in d["models"]),"datasets_admitted":sum(x["training_approved"] for x in d["datasets"]),"checkpoint_ready":False}
def gate(corpus,model):
    if corpus["status"]!="REFERENCE_CORPUS_EXACT_SPLIT_CHECKED" or model["status"]!="CHECKPOINT_ENTRY_EVIDENCE":raise ValueError("Wrong upstream receipts")
    stages=[
      {"stage":"pinned_reference_corpus_and_exact_split_check","status":"COMPLETE"},
      {"stage":"source_registry_and_bounded_weight_evidence","status":"COMPLETE"},
      {"stage":"semantic_temporal_data_and_external_source_admission","status":"BLOCKED"},
      {"stage":"verified_lineage_rights_native_graph_and_heterogeneous_integration","status":"BLOCKED"},
      {"stage":"standalone_unified_checkpoint_construction","status":"BLOCKED_BY_PREREQUISITES"},
      {"stage":"native_runtime_and_bounded_performance_pilot","status":"BLOCKED_BY_PREREQUISITES"},
      {"stage":"unified_trading_finetuning","status":"BLOCKED_BY_PREREQUISITES"},
      {"stage":"general_purpose_training","status":"BLOCKED_BY_TRADING_ACCEPTANCE"}]
    return {"status":"TRAINING_ENTRY_BLOCKED","stages":stages,"corpus_receipt_sha256":hashlib.sha256(json.dumps(corpus,sort_keys=True).encode()).hexdigest(),"model_receipt_sha256":hashlib.sha256(json.dumps(model,sort_keys=True).encode()).hexdigest(),"models":model["models"],"datasets":model["datasets"],"training_ready":False,"training_submitted":False}
def main():
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["corpus","models","gate"]);p.add_argument("--root",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.stage=="corpus":r=reference_corpus(a.root,a.out)
    elif a.stage=="models":r=readiness()
    else:r=gate(json.loads((a.root/"corpus"/"receipt.json").read_text()),json.loads((a.root/"models"/"receipt.json").read_text()))
    (a.out/"receipt.json").write_text(json.dumps(r,indent=2))
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
