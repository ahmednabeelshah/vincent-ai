import copy,hashlib,json,random
from collections import Counter
from .semantics import VARIANTS,SCHEMAS,verify
from experiments.v9b_round7_origin.legacy import core

def run():
    rng=random.Random(7514);report={};total=Counter();false=0;attacks=0
    if set(VARIANTS)!=set(SCHEMAS):raise ValueError("registry incomplete")
    for name,(family,v) in VARIANTS.items():
        counts=Counter()
        for split,n in (("train",12),("validation",4)):
            for i in range(n):
                item=family.generate(rng,split,name).to_dict()
                status,_=verify(item);counts[status]+=1;total[status]+=1
                if split=="train":
                    for k in ("answer","reference","prompt","id"):
                        bad=copy.deepcopy(item);bad[k]+=" invalid";attacks+=1
                        false+=int(verify(bad)[0]=="verified")
        report[name]=dict(counts)
    return dict(scope="all_original_synthetic_variants",variants=report,variant_count=len(report),statuses=dict(total),attacks=attacks,false_admits=false,
                source_rows_read=0,private_admission=False,promotion=False)
