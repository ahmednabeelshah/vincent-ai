"""Custodian-side validation of externally supplied evidence. Cannot issue a promotion."""
from bootstrap_r3 import HERE
from gates import INV, require, digest, sha64
from evaluation import fixed, blind_scores, block_overlap

ADDITIONAL=("direct_kd_replay","last_only","ungated","format_only","cheap_composition")
REQUIRED=("candidate","scorer","parent_correct_ids","tokenizer","training_inventory",
          "all_control_hashes","precommit","custody_key","retention_panel","exclusion_corpus")

def validate_lock(lock):
    require(lock and lock.get("parent")==INV["parent"] and lock.get("panel")==INV["blocked_panel"]
            and all(sha64(lock.get(k)) for k in REQUIRED) and lock.get("eligible") is True
            and lock.get("disabled_exact") is True and lock.get("all_development_gates") is True
            and type(lock.get("peer_kd")) is bool and type(lock.get("freeze_time")) is int
            and lock["freeze_time"]>0,"no eligible frozen candidate")

def retention(before,after):
    require(before and set(before)==set(after) and
            all(type(v) is bool for pred in (before,after) for v in pred.values())
            and any(before.values()),"retention coverage")
    lost=sum(before[k] and not after[k] for k in before)
    return dict(previous=sum(before.values()),lost=lost,passed=lost==0)

def fixed_pairs(tasks,baseline,candidate,lock):
    """Raw responses must be separately reproduced, matched by id and frozen before grading."""
    validate_lock(lock)
    from vincent.neural_fusion.paired_checkpoint_eval import canonical_hash,score_pairs
    require(canonical_hash(tasks)==INV["blocked_panel"] and len(tasks)==176,"wrong tasks")
    ids=[q["id"] for q in tasks]
    require(set(ids)==set(baseline)==set(candidate),"missing response")
    details=score_pairs(tasks,[baseline[k] for k in ids],[candidate[k] for k in ids])["details"]
    survived=sorted(r["id"] for r in details if r["baseline_correct"])
    require(digest(survived)==lock["parent_correct_ids"],"different parent success set")
    return fixed([r["baseline_correct"] for r in details],[r["candidate_correct"] for r in details],
                 [r["family"]=="scanner" for r in details],lock["panel"])

def preflight(lock,sealed,history,receipt):
    """Run within custody only. The caller verifies signatures and consumes a one-use ledger entry."""
    validate_lock(lock)
    require(receipt["lock"]==digest(lock) and receipt["custody"]==lock["custody_key"]
            and receipt["panel"]==digest(sealed) and receipt["exclusion_corpus"]==lock["exclusion_corpus"]
            and receipt["unspent"] is True and receipt["independent_review"] is True
            and receipt["signature_checked"] is True and receipt["creation_time"]>lock["freeze_time"]
            and receipt["scorer"]==lock["scorer"] and receipt["frozen_candidate"]==lock["candidate"]
            and receipt["control_hashes"]==lock["all_control_hashes"],"custody failure")
    require(len(sealed)==len({x["id"] for x in sealed})==len({x["prompt"] for x in sealed})==1024,
            "missing or duplicated prompt")
    require(history and digest(history)==lock["exclusion_corpus"],"incomplete exclusion record")
    block_overlap([x["prompt"] for x in sealed],history)

def review(lock,receipt,sealed,history,historical,old_before,old_after,grades,controls,repeat):
    preflight(lock,sealed,history,receipt)
    require(receipt["retention_panel"]==lock["retention_panel"] and
            receipt["retention_grades"]==digest([old_before,old_after]) and
            receipt["fixed_evidence"]==digest(historical) and
            repeat==receipt["predictions_manifest"] and receipt["independent_repeat"] is True,
            "repeat or retention binding")
    keep=retention(old_before,old_after)
    require(keep["passed"] and historical["passes"] and historical["losses"]==0 and
            historical["scanner"]>11 and historical["correct"]-historical["scanner"]>4,"regression")
    score=blind_scores(grades,controls,[x["id"] for x in sealed],[x["domain"] for x in sealed],
                       [x["family"] for x in sealed],receipt,peer_kd=lock["peer_kd"],additional=ADDITIONAL)
    return dict(historical=historical,retention=keep,independent=score,promotion=False)
