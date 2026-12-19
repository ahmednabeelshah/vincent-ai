"""Pure research decisions over private, independently authenticated stage records.

No network calls, dispatch, production flags or hidden acceptance access. A
recommendation is input to a new review, never authorization to run a job.
"""
from collections import defaultdict
import math
import re

from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import digest
from .repair import ARMS

SEEDS = (13,29,47)
STAGES = (10,25,50,100,250,500,1000,2000)
HASH = re.compile("[0-9a-f]{64}")


def losses(x,y):
    require(len(x)==len(y)>0 and all(type(b) is bool for b in (*x,*y)), "invalid outcomes")
    return sum(a and not b for a,b in zip(x,y))


def validate(row):
    require(row["arm"] in ARMS and row["seed"] in SEEDS and row["step"] in STAGES
            and type(row["step"]) is int and type(row["seed"]) is int, "unknown trial")
    require(row["scope"] in ("fixture","private") and type(row["stable"]) is bool and
            all(HASH.fullmatch(row[k]) for k in ("protocol","trajectory","checkpoint","previous")),
            "unverified trial identity")
    require(type(row["seconds"]) in (float,int) and math.isfinite(row["seconds"])
            and row["seconds"]>0, "invalid trial cost")
    for k,n in (("dev",36),("parent_dev",36),("transfer",16),("parent_transfer",16),("first",4)):
        require(len(row[k])==n and all(type(b) is bool for b in row[k]), "partial evidence")
    require(sum(row["parent_dev"])==1, "parent control drift")
    return row["step"],row["seed"],row["arm"]


def assess(rows, stage, *, budget_s, scope="private"):
    """Strict paired gains over parent AND matched optimization. Reject attrition."""
    require(stage in STAGES and 0 < budget_s <= 86400 and scope in ("private","fixture"),
            "bounded decision")
    index, by_arm = {}, defaultdict(list)
    for row in rows:
        key = validate(row)
        require(row["scope"] == scope and key not in index, "mixed scope or duplicate evidence")
        index[key] = row
        if row["step"] == stage:
            by_arm[row["arm"]].append(row)
    results = []
    i = STAGES.index(stage)
    next_step = STAGES[i+1] if i+1 < len(STAGES) else None
    for arm in ARMS[1:]:
        trials = by_arm[arm]
        reason, gains, costs = set(), [], []
        if len(trials) != len(SEEDS):
            reason.add("incomplete")
        for row in trials:
            seed = row["seed"]
            ctrl = index.get((stage,seed,"control"))
            if not ctrl:
                reason.add("missing_control")
                continue
            require(all(row[k]==ctrl[k] for k in ("protocol","trajectory","parent_dev","parent_transfer")),
                    "unmatched arms")
            if not row["stable"] or not ctrl["stable"]:
                reason.add("unstable")
            if i:
                for current in (row,ctrl):
                    previous = index.get((STAGES[i-1],seed,current["arm"]))
                    require(previous and previous["checkpoint"]==current["previous"] and
                            previous["protocol"]==current["protocol"], "missing or forked history")
                    if current is row and (losses(previous["dev"],row["dev"]) or
                                           losses(previous["transfer"],row["transfer"])):
                        reason.add("stage_forgetting")
                    if current is row and (sum(row["dev"]) <= sum(previous["dev"]) and
                                           sum(row["transfer"]) <= sum(previous["transfer"])):
                        reason.add("plateau")
            gain = sum(row["dev"]) - max(sum(row["parent_dev"]),sum(ctrl["dev"]))
            transfer = sum(row["transfer"]) - max(sum(row["parent_transfer"]),sum(ctrl["transfer"]))
            if gain < 2 or transfer < 1:
                reason.add("ineffective")
            if (losses(row["first"], row["transfer"][:4]) or
                any(losses(base, row[key]) for key in ("dev","transfer")
                    for base in (row["parent_"+key],ctrl[key]))):
                reason.add("regression")
            gains.append((gain,transfer))
            costs.append(row["seconds"]+ctrl["seconds"])
        complete = len(gains)==len(SEEDS)
        forecast = math.ceil(sum(costs)*1.25*(next_step-stage)/
                             (stage-(STAGES[i-1] if i else 0))) if complete and next_step else None
        if reason - {"missing_control","incomplete"}:
            state = "reject"
        elif reason or scope!="private" or not next_step:
            state = "hold"
        elif forecast > budget_s:
            state = "budget_hold"
        else:
            state = "review"
        results.append(dict(arm=arm,state=state,reasons=sorted(reason),
            worst_dev=min((a for a,b in gains),default=None),
            worst_transfer=min((b for a,b in gains),default=None),estimate_s=forecast))
    ranked = sorted((r for r in results if r["state"]=="review"),
                    key=lambda r:(-r["worst_dev"],-r["worst_transfer"],r["estimate_s"],r["arm"]))
    winner = ranked[0]["arm"] if ranked else None
    if winner and any(k[0]==next_step and k[2] in ("control",winner) for k in index):
        # A coordinator must resume exactly the started cohorts, never copy a trial.
        winner = None
    return dict(stage=stage,review_arm=winner,next_stage=next_step if winner else None,
                comparisons=results,history_sha256=digest([index[k] for k in sorted(index)]),
                promotion_allowed=False,dispatch=False)
