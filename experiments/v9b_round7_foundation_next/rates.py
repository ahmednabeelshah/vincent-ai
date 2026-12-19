"""Fixed training-only schedule and measurement helpers. Not execution admission."""
import math
RATES=(1e-5,1e-4,3e-4)

def schedule(rate,steps=8):
    if rate not in RATES or steps!=8:raise ValueError("preregistered schedule")
    return (rate,)*steps

def choose_training_rate(records):
    """Only independently screened training-calibration rows; never evaluation.
    Fail closed on invalid or incomplete data, no silent dropping of arms.
    """
    if len(records)!=3 or {r["rate"] for r in records}!=set(RATES):
        raise ValueError("incomplete rate comparison")
    if len({r["calibration_id"] for r in records})!=1:
        raise ValueError("unmatched calibration")
    candidates=[]
    for r in records:
        if r["scope"]!="training_calibration" or r["updates"]!=8 or r["parent_unchanged"] is not True:
            raise ValueError("scope or update mismatch")
        if not all(math.isfinite(r[k]) and r[k]>=0 for k in ("before_value_nll","after_value_nll","gradient_norm","relative_update_norm")):
            raise ValueError("nonfinite measurement")
        if r["before_value_nll"]!=records[0]["before_value_nll"]:
            raise ValueError("unmatched baseline")
        if r["after_value_nll"]<r["before_value_nll"] and r["gradient_norm"]>0 and r["relative_update_norm"]>0:
            candidates.append(r)
    if not candidates:return {"status":"HOLD_NO_TRAINING_SIGNAL"}
    # Prefer lower rate on exact ties; no diagnostic/independent answer score.
    best=min(candidates,key=lambda r:(r["after_value_nll"],r["rate"]))
    return {"status":"TRAINING_CALIBRATION_ONLY","rate":best["rate"],"admitted":False}
