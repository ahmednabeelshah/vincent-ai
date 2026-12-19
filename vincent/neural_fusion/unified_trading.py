"""Unified Vincent training inputs and source planning, not an inference router.
No model downloads, teacher API requests, GPU jobs, or evaluation data ingestion.
"""
import gzip
import hashlib
import json
import re
from pathlib import Path
from .cloud_execution import frontier_queue, fusion_route
from .source_review import model_inventory
from .frontier_datasets import candidates

PINNED_COMMIT = "453ea2fa12756f00f5e40b0d58a2216a8e20d9a2"
TRAIN_ASSETS = (
    ("data/quant/corpus_v1/train_chat.jsonl.gz",
     "739a4cab82171dc8171a86b4e067c8942ac0488c7958ccedd148323075e8d0a2", 29990, "synthetic_reference"),
    ("data/quant/real_v2/train.jsonl",
     "a44047ea7f36b50f3c2af5fd70c754e4faae63e8adcefe3f094e0c6075acda92", 519, "verified_real_reference"),
)
FAMILIES = ("funding", "margin", "micro", "pnl", "research", "risk", "scanner", "sizing")

def source_plan():
    """Registry only; a planned teacher is not a validated contribution."""
    return {"phase":"trading_first","target":"single_standalone_student_checkpoint",
            "student_selected":False,"individual_finetuning_required":False,
            "source_models":[{"repo":r["repo"],"route":"pending_license_runtime_and_validation",
                              "contribution_verified":False} for r in frontier_queue()],
            "additional_frontier_models":[{**r,"contribution_verified":False,"route":"pending_identity_license_runtime_and_validation"} for r in model_inventory() if r["tier"]=="frontier_additional"],
            "dataset_sources":[{"repo":r["repo"],"phases":[1,2],"status":"retained_for_review","training_approved":False} for r in candidates()],
            "prior_teacher":{"repo":"Qwen/Qwen3-32B","checkpoint_step":900,
                             "training_frozen":True,"promotable":False},
            "general_phase_locked":True}

def contribution_route(evidence):
    if not (evidence.get("license_reviewed") is True and evidence.get("training_use_permitted") is True):
        return "HOLD_LICENSE"
    if not re.fullmatch(r"[a-f0-9]{40}",str(evidence.get("revision",""))):
        return "HOLD_IDENTITY"
    if evidence.get("independent_validation_passed") is not True:
        return "HOLD_VALIDATION"
    if evidence.get("checkpoint_access_verified") is True:
        route=fusion_route(same_lineage=evidence.get("same_lineage"),
             tensor_schema_match=evidence.get("tensor_schema_match"),
             tokenizer_match=evidence.get("tokenizer_match"),license_compatible=True)
        if route=="SAME_LINEAGE_FUSION_CANDIDATE": return route
    if evidence.get("verified_training_outputs_available") is True:
        return "RESPONSE_DISTILLATION_CANDIDATE"
    return "HOLD_TEACHER_OUTPUTS"

def _hash_file(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1024*1024),b""): h.update(chunk)
    return h.hexdigest()

def reference_rows(root):
    """Only immutable allowlisted training files; never scan test/validation folders."""
    root=Path(root).resolve()
    for rel,digest,count,kind in TRAIN_ASSETS:
        p=(root/rel).resolve()
        if not p.is_relative_to(root) or _hash_file(p)!=digest:
            raise ValueError("Pinned training asset mismatch: "+rel)
        opener=gzip.open if p.suffix==".gz" else open
        seen=0
        with opener(p,"rt",encoding="utf-8") as f:
            for line in f:
                r=json.loads(line)
                if r.get("split","train")!="train": raise ValueError("Non-training row")
                prompt=r.get("prompt")
                answer=r.get("response") if kind=="synthetic_reference" else r.get("reference")
                if not isinstance(prompt,str) or not prompt.strip() or not isinstance(answer,str) or not answer.strip():
                    raise ValueError("Missing prompt/reference")
                seen+=1
                yield {"prompt":prompt,"completion":answer,"source_kind":kind,
                       "source_commit":PINNED_COMMIT,"source_sha256":digest,"split":"train"}
        if seen!=count: raise ValueError("Pinned row count mismatch")

def audit_reference_assets(root):
    counts={}
    for row in reference_rows(root):
        k=row["source_kind"]; counts[k]=counts.get(k,0)+1
    return {"status":"REFERENCE_INPUTS_VERIFIED","counts":counts,"total":sum(counts.values()),
            "teacher_outputs_verified":False,"training_performed":False}

def accept_teacher_response(*, prompt, response, source, independent_verifier, training_prompt_hashes, excluded_prompt_hashes):
    """Independent verifier must check the response, not teacher confidence.
    Prompt allowlist and exclusions must be constructed by trusted dataset tooling.
    Exact hashes supplement, not replace, semantic/time-based decontamination.
    """
    if contribution_route(source)!="RESPONSE_DISTILLATION_CANDIDATE":
        raise ValueError("Teacher source not verified")
    if not isinstance(prompt,str) or not isinstance(response,str) or not prompt.strip() or not response.strip():
        raise ValueError("Empty training candidate")
    key=hashlib.sha256(prompt.encode()).hexdigest()
    if key not in training_prompt_hashes or key in excluded_prompt_hashes:
        raise ValueError("Prompt not approved for training")
    if independent_verifier(prompt,response) is not True:
        raise ValueError("Teacher response failed independent verification")
    return {"prompt":prompt,"completion":response,"source_repo":source["repo"],
            "source_revision":source["revision"],"split":"train","source_kind":"verified_teacher"}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("--audit-root",type=Path)
    a=p.parse_args()
    print(json.dumps(audit_reference_assets(a.audit_root) if a.audit_root else source_plan(),indent=2))
