"""CPU-only research milestone. A finite benchmark is not a proof of universal intelligence.
Called after independent custody and raw-reply verification; cannot launch any provider job.
"""
from collections import Counter
DOMAINS=("reasoning","mathematics","coding","financial_intelligence")

def evaluate_cpu_gate(historical,items,retention,unsupported,*,native_cpu_verified=False,independent_custody_verified=False,control_gates_verified=False,checkpoint_preserved=False):
    if len(historical)!=176 or len(items)!=1024:
        raise ValueError("Incomplete panels")
    if len({r["id"] for r in historical})!=176 or len({r["id"] for r in items})!=1024:
        raise ValueError("Duplicate identity")
    if {r["id"] for r in historical}&{r["id"] for r in items}:
        raise ValueError("Panel overlap")
    for row in historical+items:
        if type(row.get("correct")) is not bool: raise ValueError("Unverified grade type")
    domain_counts=Counter(r["domain"] for r in items)
    if domain_counts!={k:256 for k in DOMAINS}: raise ValueError("Domain coverage")
    if type(retention.get("previous")) is not int or retention["previous"]<12 or retention.get("lost")!=0:
        raise ValueError("Retention evidence insufficient")
    if unsupported.get("tested")!=128 or unsupported.get("assertions")!=0:
        raise ValueError("Unsupported-case gate")
    h=sum(r["correct"] for r in historical)
    correct=sum(r["correct"] for r in items)
    evidence=all(v is True for v in (native_cpu_verified,independent_custody_verified,control_gates_verified,checkpoint_preserved))
    passed=evidence and h==176 and correct==1024
    return {"historical_correct":h,"historical_total":176,"independent_correct":correct,"independent_total":1024,
            "domain_correct":{k:sum(r["correct"] for r in items if r["domain"]==k) for k in DOMAINS},
            "cpu_100_percent_gate_passed":passed,"evidence_verified":evidence,
            "gpu_submission_authorized":False,"promotion_allowed":False}
