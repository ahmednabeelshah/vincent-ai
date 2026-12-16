"""Two further paired development banks, no training imports from these banks."""
import random
from ledger_data import EVENTS, STATES, delta, allowed

def counterfactual(name):
    assert name in ("C","D")
    rng=random.Random(2972 if name=="C" else 4338)
    starts={"C":("Register begins with","Vault contains","Carry on hand","Float on record"),
            "D":("Cash pool shows","Count brought forward","Seed amount","Prior close")}
    patterns={"C":("Entry {a} now {b} equals {v}","Tag {b} describes {a} for {v}",
                   "Take {v} as {a} flagged {b}","An {a} event of {v} labeled {b}"),
              "D":("Instruction {b} for the {a} worth {v}","Post type {a} using {v} per {b}",
                   "{v} belongs under {a} disposition {b}","Transaction {a} has flag {b} and size {v}")}
    for g in range(16):
        for i in range(12):
            start=(7000 if name=="C" else 9000)+g*20+i
            e=rng.randrange(8)
            s=rng.choice([j for j in range(6) if not allowed(e,j)])
            context=[(rng.randrange(8),rng.choice([0,2,3,5]),rng.randrange(40,101)) for _ in range(1+i%3)]
            if name=="D":
                context.append((rng.randrange(8),rng.choice((1,4)),rng.randrange(110,199)))
                # Avoid a vacuous flip on a canceled posting.
                if s in (1,4): s=2
            n=rng.randrange(5,35)
            pair=[]
            for side in (0,1):
                target=(e,s,n)
                if side and name=="C": target=(e,(s+1)%6,n)
                if side and name=="D": target=(e^1,s,n)
                seq=[target]+context
                if side:
                    if name=="C": seq.reverse()
                    else: rng.shuffle(seq)
                text=[starts[name][g//4]+" "+str(start)]
                y=start
                for a,b,v in seq:
                    text.append(patterns[name][g%4].format(a=EVENTS[a],b=STATES[b],v=v))
                    y+=delta(a,b,v)[1]
                text.append("Return updated reserves." if name=="C" else "Find end of day holdings.")
                pair.append(("\n".join(text),y))
            assert pair[0][1]!=pair[1][1]
            yield pair
