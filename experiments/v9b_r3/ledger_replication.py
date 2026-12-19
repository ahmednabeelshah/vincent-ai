"""Second development authoring pass. Shared author and vocabulary. Extra distractor and order change."""
from random import Random
from ledger_data import example, allowed

def second():
    rng=Random(18004)
    for g in range(16):
        for i in range(12):
            # Include both withheld and seen compositions, one ignored record, variable position.
            events=[]
            for j in range(3):
                e=rng.randrange(8)
                s=rng.choice([s for s in range(6) if allowed(e,s)==(j==1)])
                events.append((e,s,rng.randrange(24,160)))
            events.insert((g+i)%4,(rng.randrange(8),rng.choice((1,4)),rng.randrange(200,400)))
            if i%2: events.reverse()
            yield example("B",g,i,5000+g*30+i,events,
                ("By order of client {v} {s} at {n}","{n} in the {s} column for {v}",
                 "Receipt lists {v} worth {n} under {s}","Status {s} refers to {n} of {v}")[g%4],
                ("Last report showed","The book began at","Reserves were","Cash carried in")[g//4],
                "Reconcile the closing number.")
