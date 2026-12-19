"""Bounded actual-model learning campaign: generated tasks and adaptive error repair."""
from collections import Counter
from dataclasses import dataclass, asdict
import hashlib
import json
import random

SKILLS=("arithmetic","logic","instruction","trading")
SPLITS={"train":(0,48),"development":(100,6),"challenge":(200,8)}
SEED=19121926
PHASE_STEPS=(24,64,128)


@dataclass(frozen=True)
class Example:
    skill: str
    identity: str
    prompt: str
    answer: str


def examples(split, count=None, seed=SEED):
    """Exactly balanced labels. Different families/ranges for each split."""
    offset,n=SPLITS[split]
    n=n if count is None else count
    if n<2 or n%2 or n>512:raise ValueError("even bounded rows per skill")
    rng=random.Random(seed+offset)
    rows=[]
    for skill in SKILLS:
        for i,value in enumerate(rng.sample(range(100,5000),n)):
            truth=i%2==0
            a=10+3*value+offset//100
            b=rng.randrange(2,10)
            k=rng.randrange(1,5)
            if skill=="arithmetic":
                c=a+b+(-k if truth else k)
                content=f"Is {a}+{b}>{c}?";semantic=("sum_gt",a,b,c)
                expected=a+b>c
            elif skill=="logic":
                c=a+(-k if truth else k)
                content=f"A={a}, B={c}. Is A larger than B?";semantic=("gt",a,c)
                expected=a>c
            elif skill=="instruction":
                # Distinct instruction identity via unique item label. Output is the supplied letter.
                key="Y" if truth else "N"
                content=f"Item {a}: copy the letter {key}.";semantic=("copy",a,key)
                expected=key=="Y"
            else:
                exit_=a+b+(k if truth else -k)
                content=f"Toy long: buy {a}, sell {exit_}, fee {b}. Positive net PnL?"
                semantic=("net_positive",a,exit_,b);expected=exit_-a-b>0
            if expected!=truth:raise AssertionError("oracle construction")
            ident=hashlib.sha256(json.dumps(semantic).encode()).hexdigest()
            rows.append(Example(skill,ident,content+" Reply only Y or N.","Y" if expected else "N"))
    rng.shuffle(rows)
    if len({r.identity for r in rows})!=len(rows):raise ValueError("duplicate semantics")
    return rows


def training_pool():
    pool=examples("train",512)
    used=Counter();selected=[]
    for row in pool:
        key=(row.skill,row.answer)
        if used[key]<24:
            selected.append(row);used[key]+=1
    if len(selected)!=192:raise ValueError("balanced training subset")
    return len(pool),selected


def phase_policy(metrics):
    """The system selects its next intervention from measured failure categories."""
    if not metrics:return {"mode":"balanced","answer_weight":1.0,"end_weight":1.0,"skill_weights":dict.fromkeys(SKILLS,1.0)}
    groups=metrics["skills"]
    count=sum(s["tested"] for s in groups.values())
    ans=sum(s["answer_correct"] for s in groups.values())
    exact=sum(s["correct"] for s in groups.values())
    weakest=min(s["answer_correct"]/s["tested"] for s in groups.values())
    weights={k:2.0 if s["answer_correct"]/s["tested"]<=weakest else 1.0 for k,s in groups.items()}
    if ans/count<.65:
        return {"mode":"answer_repair","answer_weight":4.0,"end_weight":1.0,"skill_weights":weights}
    if (ans-exact)/count>.1:
        return {"mode":"termination_repair","answer_weight":1.0,"end_weight":3.0,"skill_weights":weights}
    return {"mode":"weak_skill_repair","answer_weight":2.0,"end_weight":1.0,"skill_weights":weights}


def exact_counts(rows, answer_hits, complete_hits):
    if not len(rows)==len(answer_hits)==len(complete_hits):raise ValueError("coverage")
    groups={k:dict(tested=0,answer_correct=0,correct=0) for k in SKILLS}
    for row,a,b in zip(rows,answer_hits,complete_hits,strict=True):
        if b and not a:raise ValueError("completion cannot precede answer")
        g=groups[row.skill];g["tested"]+=1;g["answer_correct"]+=int(a);g["correct"]+=int(b)
    return dict(skills=groups,tested=len(rows),answer_correct=sum(answer_hits),correct=sum(complete_hits))


def choose_stage(prior, current):
    """Dev only, never challenge. Must improve complete answer count."""
    if current["correct"]<=prior["correct"]:return False
    return current["correct"]/current["tested"]>=.65
