"""Second-stage equal integrated-rate schedules; conditional, not selected."""
import math
from experiments.v9b_round7_foundation_next.rates import RATES

def schedules(rate,steps=24):
    if rate not in RATES or steps!=24:raise ValueError("fixed schedule")
    # Match sum of LR across arms, not a claim of equal Adam updates.
    warm=tuple((i+1)/4 for i in range(4))
    decay=tuple(.25+.75*(1+math.cos(math.pi*i/19))/2 for i in range(20))
    curve=warm+decay
    factor=steps/sum(curve)
    return {"constant":(rate,)*steps,"warm_cosine":tuple(rate*factor*x for x in curve)}
