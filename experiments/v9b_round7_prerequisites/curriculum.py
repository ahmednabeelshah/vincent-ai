"""Public prerequisite protocol generator. NOT an admitted private curriculum.
Integer-only exact tasks, separate operand bands and explicit order.
"""
from dataclasses import dataclass
from hashlib import sha256
from itertools import product
from collections import Counter

OPS=("add","subtract","multiply","divide")
BANDS={"train":tuple(range(2,10)),"calibration":tuple(range(11,16)),"development":tuple(range(17,22))}
ORDERS=(("add","multiply"),("multiply","add"),("subtract","multiply"),("multiply","subtract"))
WORDS={"add":"add","subtract":"subtract","multiply":"multiply by","divide":"divide by"}

@dataclass(frozen=True)
class Task:
    split:str
    start:int
    steps:tuple

    @property
    def family(self):return "-".join(op for op,_ in self.steps)

def solve(t):
    if t.split not in BANDS or type(t.start) is not int or not 1<=len(t.steps)<=2:
        raise ValueError("task schema")
    # Division starts with a product to keep exact integer answers.
    band=BANDS[t.split]
    if t.start not in band and not (len(t.steps)==1 and t.steps[0][0]=="divide" and t.steps[0][1] in band and t.start%t.steps[0][1]==0 and t.start//t.steps[0][1] in band):
        raise ValueError("operand band")
    x=t.start;trace=[]
    for op,b in t.steps:
        if op not in OPS or type(b) is not int or b not in band:raise ValueError("operation")
        if op=="add":x+=b
        elif op=="subtract":x-=b
        elif op=="multiply":x*=b
        else:
            if x%b:raise ValueError("noninteger division")
            x//=b
        trace.append(x)
    return tuple(trace)

def independent(t):
    # Separate integer reference via unit increments/decrements, repeated addition,
    # and exhaustive quotient search; does not reuse solve().
    x=t.start;trace=[]
    for op,b in t.steps:
        if op in ("add","subtract"):
            for _ in range(b):x+=1 if op=="add" else -1
        elif op=="multiply":
            x=sum(x for _ in range(b))
        elif op=="divide":
            candidates=[q for q in range(-abs(x),abs(x)+1) if sum(q for _ in range(b))==x]
            if len(candidates)!=1:raise ValueError("independent division")
            x=candidates[0]
        else:raise ValueError("unknown operation")
        trace.append(x)
    return tuple(trace)

def build(split,depth):
    if split not in BANDS or depth not in (1,2):raise ValueError("split or depth")
    band=BANDS[split]
    if depth==1:
        return [Task(split,a*b if op=="divide" else a,((op,b),)) for op,a,b in product(OPS,band,band)]
    return [Task(split,a,((o,b),(p,c))) for (o,p),a,b,c in product(ORDERS,band,band,band)]

def render(t,trace=False):
    expected=solve(t)
    if expected!=independent(t):raise ValueError("oracle disagreement")
    # Render the same question for both representations; label never in prompt.
    q=f"Start with {t.start}. "+". Then ".join(f"{WORDS[op].capitalize()} {b}" for op,b in t.steps)+". Return the integer on one final ANSWER: line."
    # "Subtract b" is unambiguous in the sequential context.
    a="ANSWER: "+str(expected[-1])
    if trace:a="\n".join(f"Step {i+1}: {v}" for i,v in enumerate(expected))+"\n"+a
    return dict(id=sha256(q.encode()).hexdigest(),prompt=q,answer=a,expected=str(expected[-1]),family=t.family,split=t.split)

def validate():
    ids=set();counts={};answer_counts={}
    for split in BANDS:
        for depth in (1,2):
            rows=build(split,depth)
            name=f"{split}_{depth}"
            for t in rows:
                a,b=render(t),render(t,True)
                if a["id"] in ids or a["prompt"]!=b["prompt"] or not b["answer"].endswith(a["answer"]):
                    raise ValueError("identity or representation")
                ids.add(a["id"])
            counts[name]=dict(Counter(t.family for t in rows))
            answer_counts[name]=len({solve(t)[-1] for t in rows})
    return dict(unique_prompts=len(ids),counts=counts,distinct_values=answer_counts,private_admission=False)

def prerequisite_gate(before,after):
    """Fixed DEVELOPMENT-only stop/go; no example selection or LR tuning.
    All four families must be complete and perfectly solved, no lost prior case.
    """
    if set(before)!=set(OPS) or set(after)!=set(OPS):raise ValueError("family coverage")
    for op in OPS:
        a,b=before[op],after[op]
        if len(a)!=25 or len(b)!=25 or any(type(x) is not bool for x in [*a,*b]):raise ValueError("panel coverage")
    good=all(all(after[op]) and not any(a and not b for a,b in zip(before[op],after[op],strict=True)) for op in OPS)
    return dict(status="PREREQUISITES_MET_DEV_ONLY" if good else "HOLD_PREREQUISITES",promotion_allowed=False,private_admission=False)
