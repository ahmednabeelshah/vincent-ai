"""Matched counterfactual tasks and failure-sensitive learning policy."""
from dataclasses import dataclass
from collections import defaultdict
import hashlib
import random

SKILLS=("arithmetic","logic","instruction","trading")
SEED=19122961
STEPS=(32,80,128)
# Disjoint operand intervals, including an extrapolation challenge.
RANGES={"train":(20000,20999,48),"development":(22000,23999,12),"challenge":(25000,29999,16)}

@dataclass(frozen=True)
class PairRow:
    skill: str
    identity: str
    pair: str
    prompt: str
    answer: str


def paired_rows(split):
    low,high,count=RANGES[split]
    rng=random.Random(SEED+low)
    rows=[]
    for skill in SKILLS:
        for a in rng.sample(range(low+8,high-8),count):
            b=rng.randint(2,7)
            k=rng.randint(1,3)
            pair=hashlib.sha256(f"{skill}:{a}:{b}:{k}".encode()).hexdigest()
            for truth in (True,False):
                if skill=="arithmetic":
                    c=a+b+(-k if truth else k)
                    prompt=f"Check the inequality: {a}+{b} > {c}."
                    expected=a+b>c
                elif skill=="logic":
                    x,y=(a+k,a) if truth else (a,a+k)
                    prompt=f"Compare left {x} and right {y}. Is left greater?"
                    expected=x>y
                elif skill=="instruction":
                    key="Y" if truth else "N"
                    prompt=f"Record number {a}. Repeat only the marked code: {key}."
                    expected=key=="Y"
                else:
                    buy,sell=(a,a+b+k) if truth else (a+b+k,a)
                    prompt=f"Simulated position: entry {buy}; exit {sell}; total cost {b}. Is exit minus entry minus cost positive?"
                    expected=sell-buy-b>0
                if expected is not truth:raise AssertionError("pair oracle")
                answer="Y" if truth else "N"
                text=prompt+" Answer only Y or N."
                identity=hashlib.sha256(text.encode()).hexdigest()
                rows.append(PairRow(skill,identity,pair,text,answer))
    # Shuffle intact counterfactual pairs, never expose pair metadata to model.
    pairs=[rows[i:i+2] for i in range(0,len(rows),2)]
    rng.shuffle(pairs)
    result=[r for p in pairs for r in p]
    pair_indices(result)
    return result


def pair_indices(rows):
    if len({r.identity for r in rows})!=len(rows):raise ValueError("duplicate row")
    groups=defaultdict(dict)
    for i,r in enumerate(rows):
        if r.answer not in ("Y","N") or r.answer in groups[r.pair]:raise ValueError("pair label")
        groups[r.pair][r.answer]=i
    if any(set(p)!={"Y","N"} or rows[p["Y"]].skill!=rows[p["N"]].skill for p in groups.values()):
        raise ValueError("pair completeness")
    return [(p["Y"],p["N"]) for p in groups.values()]


def diagnostics(rows,predictions,complete,binary=None):
    """Actual unrestricted first-token and termination scoring, plus diagnostic-only binary readout."""
    n=len(rows)
    if not n or len(predictions)!=n or len(complete)!=n or (binary is not None and len(binary)!=n):raise ValueError("coverage")
    pairs=pair_indices(rows)
    hits=[r.answer==p for r,p in zip(rows,predictions,strict=True)]
    if any(c and not h for c,h in zip(complete,hits,strict=True)):raise ValueError("invalid completion")
    d=dict(tested=n,correct=sum(complete),answer_correct=sum(hits),
        predicted_y=predictions.count("Y"),predicted_n=predictions.count("N"),
        predicted_other=sum(p not in ("Y","N") for p in predictions),
        true_y_correct=sum(c and r.answer=="Y" for r,c in zip(rows,complete,strict=True)),
        true_n_correct=sum(c and r.answer=="N" for r,c in zip(rows,complete,strict=True)),
        pairs=len(pairs),pair_both=sum(complete[i] and complete[j] for i,j in pairs),
        pair_same_label=sum(predictions[i]==predictions[j] and predictions[i] in ("Y","N") for i,j in pairs))
    for skill in SKILLS:
        d[skill+"_correct"]=sum(c and r.skill==skill for r,c in zip(rows,complete,strict=True))
        d[skill+"_pair_both"]=sum(complete[i] and complete[j] and rows[i].skill==skill for i,j in pairs)
    if binary is not None:
        d["binary_correct"]=sum(r.answer==p for r,p in zip(rows,binary,strict=True))
        d["binary_pair_both"]=sum(binary[i]=="Y" and binary[j]=="N" for i,j in pairs)
    return d


def choose_policy(metrics=None):
    if metrics is None:
        return dict(mode="pair_balanced_ce",margin=0.,answer=2.,end=1.)
    if metrics["answer_correct"]/metrics["tested"]>=.65 and (metrics["answer_correct"]-metrics["correct"])/metrics["tested"]>.1:
        return dict(mode="termination_repair",margin=1.,answer=2.,end=4.)
    if metrics["pair_both"]/metrics["pairs"]<.5:
        return dict(mode="contrastive_repair",margin=3.,answer=3.,end=1.)
    return dict(mode="consolidate_discrimination",margin=1.,answer=2.,end=2.)


def eligible(metrics):
    return (metrics["correct"]/metrics["tested"]>=.65 and metrics["pair_both"]/metrics["pairs"]>=.5
            and min(metrics["true_y_correct"],metrics["true_n_correct"])/(metrics["tested"]/2)>=.5)


def next_research(metrics,eligible_candidate):
    """Recorded failure categories, not claims of root-cause proof."""
    if eligible_candidate:return "fresh_generalization_before_scale"
    if metrics["predicted_other"]/metrics["tested"]>.25:return "repair_unrestricted_output"
    if metrics["pair_same_label"]/metrics["pairs"]>=.5:return "test_upstream_representation_not_more_head_steps"
    if metrics["answer_correct"]-metrics["correct"]>metrics["tested"]*.1:return "repair_termination"
    if metrics["pair_both"]/metrics["pairs"]<.5:return "test_upstream_pair_discrimination"
    return "test_retention_or_generalization"


def margin_loss(logits,y_id,n_id):
    """Batch order: consecutive Y,N counterfactuals. Contrast difference must be positive."""
    import torch.nn.functional as F
    if logits.ndim!=2 or logits.shape[0]%2 or logits.shape[0]<2 or y_id==n_id:raise ValueError("pair logits")
    delta=logits[:,y_id]-logits[:,n_id]
    # Individual margins prevent opposite-label but globally biased predictions.
    return .5*(F.softplus(1-delta[::2]).mean()+F.softplus(1+delta[1::2]).mean())+F.softplus(2-(delta[::2]-delta[1::2])).mean()
