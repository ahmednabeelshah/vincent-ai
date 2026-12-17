"""Conservative C screening gate. Does not authenticate receipts or authorize promotion."""
import math
import statistics

METRICS=("train_s_per_update","ttft_s","decode_s_per_token",
         "peak_tree_rss_bytes","persistent_bytes","io_bytes_per_update",
         "cold_start_s","restore_s")
PROOFS=("source_inventory_exact","source_restore_exact","native_bypass_exact",
        "checkpoint_restore_exact","heldout_frozen","matched_workload",
        "independent_review","statistical_noninferiority_zero_margin")
EXACT=("logits_exact","gradients_exact","optimizer_exact","continuation_exact")

def screen(receipt, expected_sources):
    """Receipt must be independently verified elsewhere. Missing/invalid => HOLD."""
    try:
        return _screen(receipt,expected_sources)
    except (KeyError,TypeError,ValueError,OverflowError):
        return {"status":"HOLD","reason":"invalid_or_missing_evidence","promotion_allowed":False}

def _screen(r,expected):
    def hold(reason):
        return {"status":"HOLD","reason":reason,"promotion_allowed":False}
    if len(expected)!=27 or len(set(expected))!=27:
        return hold("invalid_source_registry")
    if set(r["sources"])!=set(expected) or len(r["sources"])!=27:
        return hold("source_coverage")
    if any(r["proofs"].get(k) is not True for k in PROOFS):
        return hold("quality_proofs")
    if r["mode"] not in ("exact","learned"):
        return hold("mode")
    if r["mode"]=="exact" and any(r["proofs"].get(k) is not True for k in EXACT):
        return hold("numerical_parity")
    groups=r["groups"]
    if not groups or set(g["source"] for g in groups)!=set(expected):
        return hold("baseline_coverage")
    if len({(g["source"],g["domain"]) for g in groups})!=len(groups):
        return hold("duplicate_group")
    for g in groups:
        if not isinstance(g["domain"],str) or not g["domain"]:
            return hold("domain")
        a,b=g["reference"],g["candidate"]
        if not a or set(a)!=set(b) or any(type(v) is not bool for v in list(a.values())+list(b.values())):
            return hold("item_identity")
        if any(a[k] and not b[k] for k in a):
            return hold("lost_correct_item")
    ratios={}
    for metric in METRICS:
        rows=r["paired_resources"][metric]
        if len(rows)<3 or len({x["pair_id"] for x in rows})!=len(rows):
            return hold("insufficient_independent_repeats")
        for x in rows:
            for k in ("reference","candidate"):
                v=x[k]
                if type(v) not in (float,int) or not math.isfinite(v) or v<=0:
                    return hold("invalid_resource")
        ratios[metric]=statistics.median(x["candidate"]/x["reference"] for x in rows)
    if any(v>1 for v in ratios.values()):
        return {"status":"HOLD","reason":"resource_tradeoff","ratios":ratios,"promotion_allowed":False}
    if not any(v<1 for v in ratios.values()):
        return hold("no_measured_improvement")
    return {"status":"SCREEN_PASS_ACTUAL_REVIEW_REQUIRED" if r["actual_model"] is True else "SCREEN_PASS_FIXTURE_ONLY",
            "ratios":ratios,"promotion_allowed":False}
