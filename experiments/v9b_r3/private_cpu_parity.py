"""Private CPU evaluation: reference remains authoritative on new workloads."""
import os
import time

def paired_decode(model,tok,prompts,reference,accelerated,check,*,report):
    if os.environ.get("GITHUB_ACTIONS")=="true" or os.environ.get("VINCENT_CPU_PROFILE")=="github-public":
        raise ValueError("private execution denied")
    if not 1<=len(prompts)<=36:
        raise ValueError("bounded development panel")
    options=dict(max_new_tokens=64,batch_size=3,progress_check=check)
    t=time.monotonic()
    expected=reference(model,tok,prompts,**options)
    report["reference_seconds"]=time.monotonic()-t
    if len(expected)!=len(prompts):
        raise ValueError("incomplete reference")
    detail={}
    t=time.monotonic()
    actual=accelerated(model,tok,prompts,report=detail,**options)
    report["incremental_seconds"]=time.monotonic()-t
    report["incremental_used"]=detail.get("mode")=="incremental"
    report["fallback_count"]=len(detail.get("fallbacks",[]))
    report["exact_cases"]=sum(a==b for a,b in zip(expected,actual))
    report["cases"]=len(prompts)
    report["exact"]=actual==expected
    # No new checkpoint or panel inherits the nine-case proof automatically.
    return actual if report["exact"] else expected

def parity_fields(expected,actual):
    keys=("loss","gradient","weight","mean","variance","steps","frozen","rng")
    return all(k in expected and k in actual and expected[k]==actual[k] for k in keys)
