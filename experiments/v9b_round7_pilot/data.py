"""Build bounded training cohorts only from independently verified source audit.
Never emit the rows, token IDs, private fingerprints, or private outputs."""
import json
from collections import defaultdict
from pathlib import Path
from .admit import VOLUME,private_file,require,digest
from experiments.v9b_round7_complete.audit import audit
def load(tok,g,lease):
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks
    from experiments.v9b_r3.round45_data_boundary import signatures
    from experiments.v9b_round5.curriculum import make_row
    from experiments.v9b_round6.data import _Protected,_normalize
    train,_=load_verified_trading_corpus(VOLUME/"native_unification_inputs_v2/corpus")
    val,_=load_pinned_validation(VOLUME/"native_unification_inputs_v2/validation")
    historical,receipt=build_panels(train,val)
    require(receipt["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec","historical identity")
    # Owner-authenticated deny-only independent fingerprints; no sealed answer data.
    closed=json.loads(private_file(g["deny_path"],g["deny_sha256"]).read_text())
    require(closed.get("schema")=="round7-independent-deny-v1" and closed.get("panel_count")==1024 and closed.get("near_template_reviewed") is True,"independent panel deny")
    deny=set(closed["keys"]);require(len(deny)>=1024 and all(len(k)==64 and all(x in "0123456789abcdef" for x in k) for k in deny),"deny keys")
    panel=json.loads(private_file(g["panel_path"],g["panel_file_sha256"]).read_text())
    require(set(panel)=={"retention","transfer","composition"} and all(len(x)==12 for x in panel.values()),"panel size")
    tasks=[dict(t,panel=kind) for kind in ("retention","transfer","composition") for t in panel[kind]]
    require(len({t["id"] for t in tasks})==36 and len({t["prompt"] for t in tasks})==36,"panel identities")
    for t in tasks:
        require(isinstance(t["expected"],str) and isinstance(t["family"],str) and isinstance(t["prompt"],str) and len(t["prompt"])<=8192,"panel schema")
        from decimal import Decimal
        require(Decimal(t["expected"]).is_finite(),"numeric eval only")
        require(len(tok.encode(tok.render_chat([{"role":"user","content":t["prompt"]}],add_generation_prompt=True)))+64<=512,"panel context")
    # Refuse panel contamination with the full original train corpus,
    # not merely the small selected training subset.
    panel_keys=set()
    for t in tasks:
        k,ok=signatures(_normalize(t["prompt"]))
        require(ok and not k&(panel_keys|deny),"panel overlap")
        panel_keys.update(k)
    train_keys=set()
    for r in train:
        k,_=signatures(_normalize(r["messages"][0]["content"]));train_keys.update(k)
    require(not panel_keys&train_keys,"development overlap")
    protected=historical+fresh_tasks(seed=261219,per_family=4)+tasks
    raw=VOLUME/"native_unification_inputs_v2/original_source"
    report,eligible=audit(tok,train,val,protected,raw,lease,independent_deny=deny)
    require(report["scanned"]==30509 and sum(report["statuses"].values())==30509,"full audit accounting")
    # A conservative deny-only filter on the already reconstructed cohort.
    pools=defaultdict(list)
    for row,d in eligible:
        lease()
        q=row["messages"][0]["content"];k,ok=signatures(_normalize(q))
        if not ok or k&deny:continue
        from copy import deepcopy
        full=deepcopy(row);full["provenance"]["family"]=d["family"]
        compact=deepcopy(full);compact["messages"][1]["content"]=d["compact"]
        a,b=make_row(tok,full,512),make_row(tok,compact,512)
        if a and b:pools[d["family"]].append((a,b))
    counts={k:len(v) for k,v in pools.items()}
    report.update(pilot_domains=counts,pilot_eligible=sum(counts.values()))
    # Audit mode derives the exact same candidate cohort without granting training.
    complete=report["source_counts"]["synthetic"]==29990 and report["source_counts"]["real"]==519 and report["statuses"].get("source_missing",0)==0
    if not complete and "plan" not in g:
        report["cohort_ready"]=False;return report,None,None
    require(complete,"raw source incomplete")
    domains=sorted(k for k,v in pools.items() if len(v)>=8)
    if len(domains)<3 and "plan" not in g:
        report["cohort_ready"]=False;return report,None,None
    require(len(domains)>=3,"insufficient verified current/replay")
    # Fixed canonical selection, not performance tuning: 4 current+4 replay
    # reserved per domain, select four paired updates (two rows/update).
    reserve={}
    for k in domains:
        reserve[k]=sorted(pools[k],key=lambda r:r[0].key)[:8]
    schedule=[]
    for i in range(4):
        k=domains[i%len(domains)];j=i//len(domains)
        schedule.append((reserve[k][j],reserve[k][4+j][0]))
    require(len({r.key for (r,_),rp in schedule}|{rp.key for _,rp in schedule})==8,"replay identity")
    identity=digest([[(list(a.ids),list(b.ids),list(r.ids)) for (a,b),r in schedule],tok.sha256()])
    if "plan" not in g:
        # Aggregate experiment commitments only, no per-row identifiers or text.
        report.update(cohort_ready=True,curriculum_digest=identity,panel_digest=digest(tasks))
        return report,None,None
    require(identity==g["plan"]["curriculum_digest"] and digest(tasks)==g["plan"]["panel_digest"],"reviewed private cohort drift")
    return report,schedule,tasks
