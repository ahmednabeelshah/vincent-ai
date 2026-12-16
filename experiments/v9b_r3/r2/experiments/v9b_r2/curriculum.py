"""Synthetic development only. No final challenge, trading feed, or source-model call."""
from decimal import Decimal
from gates import require,DOMAINS,digest
from evaluation import firewall,block_overlap

def row(split,domain,family,derivation,prompt,y,**kw):
    return dict(split=split,domain=domain,family=family,derivation=derivation,prompt=prompt,
                answer=int(y),id=digest([split,prompt]),**kw)

def lessons():
    rows=[]
    # Minimal pairs. Flip posting state, never the amount or account.
    for i in range(32):
        a,b,c=120+i,5+(i*3)%17,2+i%3
        for sign in (-1,1):
            for posted in (False,True):
                event="charge" if sign<0 else "refund"
                status="settled" if posted else "voided before settlement"
                prompt=(f"A wallet holds {a}. A {event} of {b} was {status}. "
                        f"An executed service debit of {c} follows. State ending cash.")
                delta=sign*b if posted else 0
                subtotal=a+delta
                final=subtotal-c
                # Second implementation uses explicit double-entry cash sides.
                inflow=Decimal(b) if posted and event=="refund" else Decimal(0)
                outflow=Decimal(c)+(Decimal(b) if posted and event=="charge" else Decimal(0))
                require(Decimal(a)+inflow-outflow==final and subtotal==final+c,"teacher verification")
                trace=f"{a} {delta:+d} = {subtotal}\n{subtotal} - {c} = {final}\nANSWER: {final}"
                rows.append(row("train","finance","posting","conditional_sign_then_fee",prompt,final,
                                trace=trace,priority=not posted or sign<0,group=i))
    return rows

def replay_pool():
    out=[]
    for i in range(32):
        k=20+i
        for posted in (False,True):
            tag="cleared" if posted else "unsettled"
            q=f"An entry for {k} is {tag}. Count cleared entries in this one-entry record."
            out.append(row("replay","finance","clearing","count_settled",q,posted))
    return out

def probes(split):
    structures={
        "map_a":(("position_offset","index_plus_offset"),("residue","euclidean_remainder"),
                 ("list_repetition","length_of_concatenation"),("budget","starting_minus_quantity_cost")),
        "map_b":(("rank_reversal","invert_one_based_index"),("packet_count","integer_quotient"),
                 ("negative_subscript","lookup_from_end"),("distribution","shares_times_net_per_share")),
        "dev":(("cyclic_motion","offset_modulo_period"),("square_gap","difference_of_squares"),
               ("loop_trace","two_step_subtraction"),("availability","exclude_contingent_credit_and_reserve"))}
    out=[]
    for d in DOMAINS:
        for i in range(4 if split!="dev" else 8):
            a,b,c=11+3*i,3+i,1+i%3
            if split=="map_a":
                q,y={
                  "reasoning":(f"The {a}th tile precedes tile K by {b} places. Which position is K?",a+b),
                  "mathematics":(f"Compute the residue of {a} modulo {b}.",a%b),
                  "coding":(f"Python result of len([{a}]*{b} + [0])?",b+1),
                  "finance":(f"A budget of {a} funds {b} purchases at {c} each. Unused funds?",a-b*c)}[d]
            elif split=="map_b":
                q,y={
                  "reasoning":(f"In a line of {a}, Kai is number {b} from the back. Rank from front?",a-b+1),
                  "mathematics":(f"How many complete packets of {b} fit into {a} beads?",a//b),
                  "coding":(f"Value of [{a}, {b}, {c}][-{c}] in Python?",[a,b,c][-c]),
                  "finance":(f"{a} shares each pay {b} cents, with {c} cents tax per share. Net cents?",a*(b-c))}[d]
            else:
                q,y={
                  "reasoning":(f"A lock cycles over {b} marks numbered from zero. Move {a} clockwise from mark {c}. Final mark?",(a+c)%b),
                  "mathematics":(f"Find the positive difference between the squares of {a} and {b}.",a*a-b*b),
                  "coding":(f"What is the final x in Python?\nx = {a}\nfor j in [{b},{c}]: x -= j",a-b-c),
                  "finance":(f"Cash {a} includes a reserve of {b}. An unapproved rebate of {c} counts for nothing. Spendable cash?",a-b)}[d]
            out.append(row(split,d,*structures[split][DOMAINS.index(d)],q,y))
    return out

def build(prior=()):
    data=dict(train=lessons(),replay=replay_pool(),map_a=probes("map_a"),map_b=probes("map_b"),dev=probes("dev"))
    firewall(data)
    block_overlap((r["prompt"] for rows in data.values() for r in rows),prior)
    return data
