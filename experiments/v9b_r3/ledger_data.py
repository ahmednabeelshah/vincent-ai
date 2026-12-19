"""Synthetic CPU development only. Labels stay here. Neither historical nor sealed tasks."""
from random import Random

EVENTS=("deposit","fee","rebate","debit","credit","withdrawal","bonus","charge")
STATES=("posted","void","opposite","settled","canceled","inverted")
SIGN=(1,-1,1,-1,1,-1,1,-1)
EFFECT=(1,0,-1,1,0,-1)

def allowed(e,s):
    # Each action has two withheld modifiers. All words appear in other contexts.
    return (s-e//2)%3!=0

def delta(e,s,x):
    a=SIGN[e]*x
    b=EFFECT[s]*a
    # Separate cash-side oracle for the artificial language. Opposite is a fresh
    # opposite entry, not a reversal netted against an earlier debit.
    plus=EVENTS[e] in ("deposit","credit","rebate","bonus")
    if STATES[s] in ("canceled","void"): audit=0
    else: audit=x if plus != (STATES[s] in ("opposite","inverted")) else -x
    assert b==audit
    return a,b

def lessons():
    rows=[]
    for e,word in enumerate(EVENTS):
        for n in range(12):
            rows.append((f"{word} {11+n}",SIGN[e],1,True))
        for s,state in enumerate(STATES):
            if not allowed(e,s): continue
            for n in range(9):
                text=(f"{word} amount {n+1} is {state}",f"{state} {word} for {n+1}",
                      f"item {word} {n+1} marked {state}")[n%3]
                # Infer teacher steps from two amount interventions, never from a test prompt.
                a,b=delta(e,s,n+1)
                c,d=delta(e,s,n+2)
                rows.append((text,c-a,(d-b)//(c-a),False))
    return rows

A_START=("Opening tally","Initial total","Fund at dawn","Start value")
A_FMT=("Line {v} was {s} for {n}","A {s} record of {n} in {v}",
       "Log {n} as {v} with status {s}","For {v} record {s} amount {n}")

def example(name,group,i,opening,events,fmt,header,question):
    result=[]
    for side in (0,1):
        lines=[header+" "+str(opening)]
        balance=opening
        for j,(e,s,n) in enumerate(events):
            x=n+side*(7+i) if j==i%len(events) else n
            if s is None:
                lines.append(fmt.format(v=EVENTS[e],n=x))
                balance+=SIGN[e]*x
            else:
                lines.append(fmt.format(v=EVENTS[e],n=x,s=STATES[s]))
                balance+=delta(e,s,x)[1]
        lines.append(question)
        result.append(("\n".join(lines),balance))
    return name,group,result

def primary():
    rng=Random(922)
    for g in range(16):
        for i in range(12):
            events=[]
            for j in range(2+i%2):
                e=rng.randrange(8)
                s=rng.choice([s for s in range(6) if not allowed(e,s)])
                events.append((e,s,rng.randrange(11,89)))
            yield example("A",g,i,1000+g*20+i,events,A_FMT[g%4],A_START[g//4],"What remains after all lines?")

def retention():
    rng=Random(811)
    for g in range(16):
        for i in range(12):
            events=[(rng.randrange(8),None,rng.randrange(10,81)) for _ in range(2+i%2)]
            yield example("old",g,i,3000+g*20+i,events,
                          ("Book the {v} of {n}","{n} via {v}","Account {v} worth {n}","Apply {v} {n}")[g%4],
                          ("Ledger balance","Account holds","Prior value","Available cash")[g//4],
                          "Compute the new amount.")
