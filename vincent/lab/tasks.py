"""Public fixtures. No market feed, credentials, private examples, or orders."""
import random
import re
from vincent.research_v2.trading_admission import build_sign_balanced_trading_cohorts
from vincent.scientist.trading_output_audit import arithmetic_oracle
from vincent.factory.contracts import require

DOMAINS = ("trading", "inventory", "motion", "routing", "composition")
COLUMNS = {
    "trading":["quantity","entry","exit","fee_per_side","funding"],
    "inventory":["demand","stock","incoming"],
    "motion":["initial","velocity","time","half_acceleration"],
    "routing":["condition","positive_branch","other_branch"],
    "composition":["factor","left","right","offset"],
}


def build(name, split):
    """The independent scoring process requests unseen splits after freeze."""
    require(name in DOMAINS and split in ("train","dev","confirmation","ood","retention"), "task")
    if name == "trading":
        panel = build_sign_balanced_trading_cohorts(master_seed=870491,
            train_per_sign=96, dev_per_sign=32, confirm_per_sign=32,
            ood_per_sign=32, retention_per_sign=32)[split]
        rows = []
        for item in panel:
            q,e,z,f,u = map(int,re.findall(r"\d+", item.prompt))
            require(str(arithmetic_oracle(item.prompt)) == item.answer, "oracle disagreement")
            rows.append(([q,e+900,z+900,f,u],int(item.answer)))
        return rows
    rng = random.Random("vincent/induction/v2/"+name)
    seen = set()
    for group in ("train","dev","confirmation","retention","ood"):
        rows = []
        while len(rows) < (288 if group == "train" else 96):
            x = tuple(rng.randint(-12,12) for _ in COLUMNS[name])
            if group == "ood":
                x = tuple(v + (50 if v >= 0 else -50) for v in x)
            if x in seen:
                continue
            seen.add(x)
            if name == "inventory":
                a,b,c = x
                y = max(a-b,0) + c
            elif name == "motion":
                a,b,c,d = x
                y = a+c*(b+c*d)
            elif name == "routing":
                a,b,c = x
                y = b if a > 0 else c
            else:
                a,b,c,d = x
                y = a*(b-c) + abs(d)
            rows.append((list(x),y))
        if group == split:
            return rows
