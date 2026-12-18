"""Summarize independently retrieved U_DYNAMIC receipts; no compute or network.

Usage: python -m experiments.vincent_unified.dynamic_receipts job1.log job2.log job3.log
Require one completed log per seed; never infer success from partial records.
"""
import json
import re
import sys
from pathlib import Path
from statistics import mean

SEEDS = {2311,3187,4729}
ARMS = {"attention","full_recurrent","persistent","recurrent","gated"}
PANELS = {"iid12","depth16","depth24","burst24"}
TASKS = {"pair","overwrite","order","conflict","compose"}
MATCH = ("initial","parameters","updates","examples","events","supervised_tokens")

def read_logs(paths):
    records = {}
    digests = set()
    for path in paths:
        contents = Path(path).read_text()
        marker = re.findall(r'U_DYNAMIC_MATCHED (\{[^\n]*\})', contents)
        # GitHub command echoes lack an actual JSON receipt.
        if len(marker) != 1: raise ValueError("missing matched terminal record")
        match = json.loads(marker[0])
        seed = match["seed"]
        if seed in records or seed not in SEEDS or match["arms"] != 5:
            raise ValueError("invalid seed or arm count")
        rows = [json.loads(x) for x in re.findall(r'U_DYNAMIC (\{[^\n]*\})',contents)]
        by_arm = {r["arm"]:r for r in rows}
        if len(rows)!=5 or set(by_arm)!=ARMS or {r["seed"] for r in rows}!={seed}:
            raise ValueError("incomplete or mixed seed receipts")
        for key in MATCH:
            if len({r[key] for r in rows})!=1: raise ValueError("unmatched "+key)
        for r in rows:
            if set(r["scores"])!=PANELS or set(r["counterfactual"])!=TASKS:
                raise ValueError("incomplete panel")
            for panel in r["scores"].values():
                if set(panel)!=TASKS or any(c["n"]!=64 or not 0<=c["exact"]<=c["first"]<=64 for c in panel.values()):
                    raise ValueError("invalid denominator or score")
            if any(c["n"]!=64 or not 0<=c["both"]<=c["correct_original"]<=64 or not c["both"]<=c["changed"]<=64 for c in r["counterfactual"].values()):
                raise ValueError("invalid counterfactual")
        records[seed]=by_arm
        digests.add(match["data_sha256"])
    if set(records)!=SEEDS or len(digests)!=1: raise ValueError("missing seed or data mismatch")
    return records,digests.pop()

def exact(r,p):
    return sum(c["exact"] for c in r["scores"][p].values())

def counter(r):
    return sum(c["both"] for c in r["counterfactual"].values())

def summarize(records,digest):
    arms={}
    for arm in sorted(ARMS):
        rows=[records[s][arm] for s in sorted(SEEDS)]
        arms[arm]=dict(
            exact={p:sum(exact(r,p) for r in rows) for p in sorted(PANELS)},
            panel_denominator=960,
            task_exact={p:{t:sum(r["scores"][p][t]["exact"] for r in rows) for t in sorted(TASKS)} for p in sorted(PANELS)},
            task_denominator=192,counterfactual_both=sum(counter(r) for r in rows),
            counterfactual_denominator=960,
            mean_train_s=mean(r["train_s"] for r in rows),
            mean_eval_s=mean(r["eval_s"] for r in rows),
            mean_peak_rss_kib=mean(r["max_rss_process_kib"] for r in rows),
            eval_s_per_correct=(sum(r["eval_s"] for r in rows)/max(1,sum(sum(exact(r,p) for p in PANELS)+counter(r)*2 for r in rows))),
            cost_note="evaluation time includes counterfactuals; denominator counts both-correct pair members only",
            parameters=rows[0]["parameters"],stored_read_slots_at_24=rows[0]["stored_read_slots_at_24"])
    checks=[]
    for seed in sorted(SEEDS):
        g=records[seed]["gated"]
        for baseline in ("attention","full_recurrent"):
            b=records[seed][baseline]
            checks.append(dict(seed=seed,baseline=baseline,
                extrapolated_gain=sum(exact(g,p)-exact(b,p) for p in PANELS-{"iid12"}),
                all_panel_task_noninferiority=all(g["scores"][p][t]["exact"]>=b["scores"][p][t]["exact"] for p in PANELS for t in TASKS),
                counterfactual_gain=counter(g)-counter(b),
                fewer_stored_slots=g["stored_read_slots_at_24"]<b["stored_read_slots_at_24"]))
    screening=all(c["extrapolated_gain"]>0 and c["all_panel_task_noninferiority"] and c["counterfactual_gain"]>0 and c["fewer_stored_slots"] for c in checks)
    return dict(data_sha256=digest,arms=arms,comparisons=checks,aggregate_screen_pass=screening,
                integration="HOLD: item-level retention, actual native parity, independent replication and private admission not established",
                limitation="Three seeds on shared public synthetic panel; descriptive not independent population confidence. Host timing noisy; no FLOP parity. No protected native outcomes.")

if __name__=="__main__":
    records,digest=read_logs(sys.argv[1:])
    print(json.dumps(summarize(records,digest),indent=2,sort_keys=True))
