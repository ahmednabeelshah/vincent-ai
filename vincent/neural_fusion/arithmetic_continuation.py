"""Answer-format curriculum and disjoint numeric evaluation for an existing native checkpoint."""
import copy
from collections import defaultdict
from decimal import Decimal
from .vincent_native.generated_references import FAMILIES, generate_reference_rows, verify_generated_rows
from .vincent_native.pilot_acceptance import numeric_answer

def curriculum():
    rows=generate_reference_rows(256,32)
    receipt=verify_generated_rows(rows)
    train=[]; val=defaultdict(list)
    for row in rows:
        p=row["provenance"]
        if p["split"]=="train":
            # The question is unchanged; teach an immediate final answer rather
            # than spending the whole generation budget on explanations.
            short=copy.deepcopy(row)
            short["messages"][1]["content"]="ANSWER: "+p["exact_answer"]
            train.append(short)
        else:
            val[p["family"]].append(row)
    # Same original eight prompts, plus 24 from the disjoint registered pool.
    evaluation=[val[family][i] for i in range(4) for family in FAMILIES]
    if len(train)!=2048 or len(evaluation)!=32:
        raise ValueError("Unexpected curriculum count")
    return train,evaluation,receipt

def score_outputs(rows, outputs):
    if len(rows)!=len(outputs):
        raise ValueError("Incomplete evaluation")
    details=[]
    for row,output in zip(rows,outputs):
        p=row["provenance"]
        answer=numeric_answer(output)
        details.append({"id":row["id"],"family":p["family"],
            "parsed":answer is not None,"correct":answer==Decimal(p["exact_answer"])})
    return {"tested":len(details),"parsed":sum(x["parsed"] for x in details),
        "correct":sum(x["correct"] for x in details),
        "original_eight_correct":sum(x["correct"] for x in details[:8]),
        "per_family":{f:{"correct":sum(x["correct"] for x in details if x["family"]==f),
                         "tested":sum(x["family"]==f for x in details)} for f in FAMILIES},
        "details":details,"fresh_external_acceptance":False}
