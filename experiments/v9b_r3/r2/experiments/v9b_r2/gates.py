"""Offline decision functions. No provider client, journal mutations or model loads."""
from pathlib import Path
import hashlib, json, random, re
from itertools import combinations
HERE = Path(__file__).resolve().parent
EVIDENCE = HERE.parents[1]/"evidence"
INV = json.loads((EVIDENCE/"inventory.json").read_text())
EXPECTED = dict(run_id=1020101952991881, job_id=371693326232422, task_run_id=1064680876097710,
                commit="717131442e2b1c895d35e1ee07076b36613464b3",
                digest="cb9c138b818771491ff0f25d415469ec01a85f9c806408bc9c28f523ebf49df7",
                ci_run=49615563743)
R1_DATA = "f8ad4b5c9b4a707465a307be203dca5736de77938e6c4d7ad3b8bc80a3d5f751"
R1_FILES = json.loads((EVIDENCE/"r1_sources.json").read_text())
DOMAINS=("reasoning","mathematics","coding","finance")

def require(value, reason):
    if not value:
        raise ValueError(reason)

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def sha64(s):
    return type(s) is str and bool(re.fullmatch("[a-f0-9]{64}",s))

def count(x,n):
    return type(x) is int and 0<=x<=n

def check_delta(d, upper, lower=None):
    g=d["gain"]; lo,hi=d["interval"]
    w,l=d["wins"],d["losses"]
    require(count(w,upper) and count(l,128-upper) and -1<=lo<=hi<=1 and g==(w-l)/128,
            "inconsistent pair changes")
    if lower is not None:
        require(upper-lower==w-l,"pair totals")
    return g>=.05 and lo>0

def decide(receipt):
    """Consume a normalized, independently checked receipt. Never authorize compute."""
    if not receipt:
        return "HOLD_R1_UNKNOWN"
    digest(receipt)
    require(all(receipt.get(k)==v for k,v in EXPECTED.items()),"wrong R1 identity")
    if not (receipt.get("journal")=="TERMINAL" and receipt.get("reconciled") is True
            and receipt.get("visible_active_count")==0 and receipt.get("both_registries_idle") is True
            and receipt.get("state")=="TERMINATED" and receipt.get("task_state")=="TERMINATED"
            and receipt.get("result")==receipt.get("task_result")=="SUCCESS"
            and type(receipt.get("task_execution_ms")) is int and receipt["task_execution_ms"]>0):
        return "HOLD_R1_UNRESOLVED_OR_NO_SUCCESS"
    r=receipt.get("report")
    if not r:
        return "HOLD_R1_NO_SCIENCE"
    require(receipt.get("report_sha256")==digest(r) and sha64(receipt.get("status_evidence_sha256"))
            and sha64(receipt.get("reconciliation_evidence_sha256")),"R1 evidence hashes")
    expected=dict(status="RESEARCH_DIAGNOSTIC_ONLY",manifest=INV["parent"],blocked_panel=INV["blocked_panel"],
                  peers=27,blocks=56,registered=29,external_admitted=0,optimizer_steps=0,
                  data_digest=R1_DATA,source=R1_FILES)
    require(all(r.get(k)==v for k,v in expected.items()) and r["parent_feature_parity"] is True
            and r["quality_acceptance"] is False and r["promotion"] is False and sha64(r["tokenizer"])
            and r["historical_prompts_checked"]>=34285 and 0<r["seconds"]<=900,"R1 provenance")
    arms=r["arms"]; diffs=r["comparisons"]; joint=arms["joint"]
    require(set(arms)=={"lexical","joint","native","permuted"} and set(diffs)=={"lexical","permuted"},"arms")
    for a in arms.values():
        require(a["n"]==256 and a["pairs"]==128 and a["unsupported"]==24 and count(a["accepted"],24)
                and all(count(a[k],256) for k in ("correct","wrong","abstain","programs"))
                and a["correct"]+a["wrong"]+a["abstain"]==256 and count(a["both"],128)
                and 2*a["both"]<=a["correct"]<=128+a["both"] and len(a["groups"])==16
                and all(x in [j/8 for j in range(9)] for x in a["groups"])
                and sum(a["groups"])*8==a["both"],"arm accounting")
    lex=arms["lexical"]
    require([lex[k] for k in ("correct","wrong","abstain","accepted","both")]==[64,16,176,7,32]
            and lex["groups"]==[int(i in (3,5,10,12)) for i in range(16)],"lexical reproduction")
    passes=[]
    for name,d in diffs.items():
        passes.append(check_delta(d,joint["both"],arms[name]["both"]))
        changes=[x-y for x,y in zip(joint["groups"],arms[name]["groups"])]
        rng=random.Random(901)
        boots=sorted(sum(rng.choices(changes,k=16))/16 for _ in range(2000))
        require(d["interval"]==[boots[49],boots[1949]],"R1 bootstrap mismatch")
    omissions=r["omissions"]
    require(set(omissions)=={x["repo"] for x in INV["sources"]}|{"all_expansion_bypassed"},"R1 coverage")
    for d in omissions.values():
        check_delta(d,joint["both"])
        correct=d["ablated_correct"]; both=joint["both"]-d["wins"]+d["losses"]
        require(count(correct,256) and 2*both<=correct<=128+both and count(d["ablated_accepted"],24)
                and count(d["ablated_abstain"],256-correct),"omission accounting")
    passed=all(passes) and joint["accepted"]==0 and diffs["lexical"]["losses"]==0
    require(r["diagnostic_gate"] is passed,"R1 gate mismatch")
    return "CONFIRM_PEERS" if passed else "VERIFIED_TRACES_ONLY"

def design(receipt,stage,study=None):
    decision=decide(receipt)
    require(decision in ("CONFIRM_PEERS","VERIFIED_TRACES_ONLY"),decision)
    if stage=="map":
        return decision,None
    require(stage=="pilot" and study is not None,"missing R2 mapping receipt")
    require(study["stage"]=="map" and study["parent"]==INV["parent"] and study["r1"]==digest(receipt)
            and study["restored"] is True and study["complete"] is True and study["pairs"]==1891
            and study["promotion"] is False and study["reconciled"] is True and sha64(study["mapping_evidence_sha256"])
            and study["independent_review"] is True,"unreviewed or incomplete map")
    names=[[x["id"] for x in INV[k]] for k in ("sources","blocks")]
    require(set(study["singles"])==set(names[0]+names[1]) and
            set(study["interactions"])=={a+"+"+b for ids in names for a,b in combinations(ids,2)}
            and set(study["block_identity"])==set(names[1]) and
            all(sha64(v) for v in study["block_identity"].values()) and
            study["route"]==decision and study["external_rows"]==0 and study["quality_acceptance"] is False
            and study["data"]==json.loads((EVIDENCE/"exclusion.json").read_text())["development_sha256"]
            and study["mapping_evidence_sha256"]==digest({k:v for k,v in study.items() if k not in
                ("mapping_evidence_sha256","independent_review","reconciled","independently_confirmed",
                 "confirmation_sha256","journal_evidence_sha256")})
            and sha64(study["journal_evidence_sha256"]),"mapping evidence mismatch")
    if decision=="VERIFIED_TRACES_ONLY":
        return decision,None
    # Select one reproducible source, no post-hoc domain search. No permanent reweighting.
    require(sha64(study["confirmation_sha256"]),"missing peer confirmation")
    eligible=[]
    for x in INV["sources"]:
        r=receipt["report"]["omissions"][x["repo"]]
        if (r["gain"]>=.05 and r["interval"][0]>0 and r["losses"]==0
                and study["singles"][x["id"]]["label"]=="useful"
                and x["id"] in study["independently_confirmed"]):
            eligible.append((-r["gain"],x["id"]))
    require(eligible,"HOLD_NO_CONFIRMED_PEER")
    return "SELECTIVE_KD",min(eligible)[1]
