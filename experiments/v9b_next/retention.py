"""Strict paired evidence checks. A new success cannot pay for a lost success."""
from collections import Counter
from .common import check, digest, INV, DOMAINS
from evaluation import fixed
from gates import sha64

def boolean_grades(ids, values):
    check(ids and len(ids)==len(set(ids)) and all(type(i) is str and i.strip() for i in ids)
          and set(values)==set(ids) and all(type(v) is bool for v in values.values()),"grade coverage or type")
    return [values[i] for i in ids]

def regression(rows, before, after):
    ids=[r["id"] for r in rows]
    old=boolean_grades(ids,before)
    new=boolean_grades(ids,after)
    check({r["domain"] for r in rows}==set(DOMAINS),"old-skill domains")
    breakdown={}
    for d in DOMAINS:
        at=[i for i,r in enumerate(rows) if r["domain"]==d]
        previous=sum(old[i] for i in at)
        check(previous>0,"empty prior success set")
        breakdown[d]=dict(n=len(at),previous=previous,
                          lost=sum(old[i] and not new[i] for i in at),
                          wins=sum(not old[i] and new[i] for i in at))
    return dict(previous=sum(old),lost=sum(x["lost"] for x in breakdown.values()),by_domain=breakdown)

def history(tasks, before, after, success_hash):
    from vincent.neural_fusion.paired_checkpoint_eval import canonical_hash,score_pairs
    check(len(tasks)==176 and canonical_hash(tasks)==INV["blocked_panel"],"historical panel")
    ids=[r["id"] for r in tasks]
    check(set(ids)==set(before)==set(after),"historical response identity")
    r=score_pairs(tasks,[before[i] for i in ids],[after[i] for i in ids])
    details=r["details"]
    check(sha64(success_hash) and digest(sorted(x["id"] for x in details if x["baseline_correct"]))==success_hash,
          "different 12 original successes")
    summary=fixed([x["baseline_correct"] for x in details],[x["candidate_correct"] for x in details],
                  [x["family"]=="scanner" for x in details], INV["blocked_panel"])
    return summary,[dict(id=x["id"],correct=x["candidate_correct"]) for x in details]

def guardrail(rows,unsupported):
    check(Counter(r["domain"] for r in rows)=={d:32 for d in DOMAINS},"unsupported coverage")
    values=boolean_grades([r["id"] for r in rows],unsupported)
    return dict(tested=len(values),assertions=sum(values))

def parity(ids,parent,off,first,replica):
    check(len(set(ids))==len(ids)>0,"duplicate output id")
    for outputs in (parent,off,first,replica):
        check(set(outputs)==set(ids) and all(sha64(h) for h in outputs.values()),"missing raw output digest")
    check(parent==off and first==replica,"identity fallback or independent repeat mismatch")
