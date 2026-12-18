"""Pre-registered paired generated-answer inference, no evaluation prompt/answer access.

Consume only fixed-parser correctness flags and audited accounting receipts.
No automatic promotion, corpus admission, or provider submission. Compare
parent, matched learning scopes and stronger information-matched controls.
"""
from dataclasses import dataclass
from math import comb, isfinite
import re

ID = re.compile(r"[a-f0-9]{64}")
REQUIRED = {"parent","adapter","selective_joint","adaptive","full",
            "primitive_first","final_only","content_history","history_control"}

@dataclass(frozen=True)
class Arm:
    name: str
    parent: str
    panel: str
    parser: str
    schedule: str
    examples: int
    context_tokens: int
    answer_labels: int
    trace_labels: int
    updates: int
    train_cpu_s: float
    generated_tokens: int
    inference_s: float
    peak_rss: int
    checkpoint_bytes: int
    actual: bool
    scientific_admission: bool
    retained: dict
    generated: dict  # sealed item hash -> (family, exact generated correctness)

def valid(a):
    if (a.name not in REQUIRED or not all(isinstance(k,str) and ID.fullmatch(k) for k in
             (a.parent,a.panel,a.parser,a.schedule)) or type(a.actual) is not bool
        or type(a.scientific_admission) is not bool
        or not all(type(x) is int and x>=0 for x in
                   (a.examples,a.context_tokens,a.answer_labels,a.trace_labels,a.updates,
                    a.generated_tokens,a.peak_rss,a.checkpoint_bytes))
        or not all(isfinite(x) and x>=0 for x in (a.train_cpu_s,a.inference_s))
        or not a.retained or not a.generated or a.answer_labels+a.trace_labels>a.context_tokens
        or set(a.retained)&set(a.generated)):
        raise ValueError("arm receipt")
    if any(not ID.fullmatch(k) or type(v) is not bool for k,v in a.retained.items()):
        raise ValueError("retention receipt")
    for k,(family,ok) in a.generated.items():
        if not ID.fullmatch(k) or not isinstance(family,str) or not family or type(ok) is not bool:
            raise ValueError("generated receipt")
    if a.name=="parent" and (a.updates or a.examples or a.context_tokens):
        raise ValueError("parent must be zero-update")
    if a.name!="parent" and min(a.examples,a.context_tokens,a.updates) <= 0:
        raise ValueError("trained arm accounting")

def paired(a,b):
    valid(a);valid(b)
    if ((a.parent,a.panel,a.parser)!=(b.parent,b.panel,b.parser)
        or set(a.generated)!=set(b.generated) or set(a.retained)!=set(b.retained)
        or any(a.generated[k][0]!=b.generated[k][0] for k in a.generated)):
        raise ValueError("panel/parent/parser mismatch")
    gains=sum(a.generated[k][1] and not b.generated[k][1] for k in a.generated)
    losses=sum(b.generated[k][1] and not a.generated[k][1] for k in a.generated)
    n=gains+losses
    p=min(1.,2*sum(comb(n,i) for i in range(min(gains,losses)+1))/(2**n))
    families={}
    for k,(family,ok) in a.generated.items():
        counts=families.setdefault(family,[0,0,0])
        counts[0]+=1;counts[1]+=int(ok);counts[2]+=int(b.generated[k][1])
    return dict(gains=gains,losses=losses,p=p,families=families,
                retained=all(not ok or a.retained[k] for k,ok in b.retained.items()))

def qualify(arms, comparisons, *, alpha=.05, minimum_family=25,min_effect=.10):
    """All comparisons fixed before opening panel. Holm correction across them.
    Matched examples/context/update budgets for trained comparisons; label
    supervision and measured CPU cost are reported separately, not equated.
    """
    if set(arms)!=REQUIRED or any(k!=v.name for k,v in arms.items()) or not comparisons:
        raise ValueError("required controls")
    if not (0<alpha<1 and 0<min_effect<1 and type(minimum_family) is int and minimum_family>0):
        raise ValueError("preregistered gate")
    for a in arms.values(): valid(a)
    if len(set(comparisons))!=len(comparisons):
        raise ValueError("duplicate contrast")
    rows=[]
    for candidate,control in comparisons:
        a,b=arms[candidate],arms[control]
        if candidate==control:raise ValueError("self contrast")
        r=paired(a,b)
        matched=(b.name=="parent" or (a.schedule,a.examples,a.context_tokens,a.updates)==
                 (b.schedule,b.examples,b.context_tokens,b.updates))
        n=len(a.generated)
        effect=(r["gains"]-r["losses"])/n
        family_gate=all(x[0]>=minimum_family and x[1]>=x[2] for x in r["families"].values())
        rows.append(dict(candidate=candidate,control=control,matched=matched,effect=effect,
                         quality=matched and r["retained"] and family_gate and effect>=min_effect,
                         **r))
    # Holm step-down, deterministic ties. No post-hoc selection.
    active=True
    for i,row in enumerate(sorted(rows,key=lambda r:(r["p"],r["candidate"],r["control"]))):
        active=active and row["p"]<=alpha/(len(rows)-i)
        row["holm_pass"]=active
    actual=all(a.actual and a.scientific_admission for a in arms.values())
    return dict(actual_admitted=actual, comparisons=rows,
                review_eligible=actual and all(r["quality"] and r["holm_pass"] for r in rows),
                promotion_allowed=False,
                accounting={k:dict(context_tokens=a.context_tokens,answer_labels=a.answer_labels,
                   trace_labels=a.trace_labels,updates=a.updates,train_cpu_s=a.train_cpu_s,
                   generated_tokens=a.generated_tokens,inference_s=a.inference_s,peak_rss=a.peak_rss,
                   checkpoint_bytes=a.checkpoint_bytes) for k,a in arms.items()})
