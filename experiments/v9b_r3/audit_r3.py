"""Offline pinned receipt and scorer reproduction. No generated parent replies available."""
import json, re, tempfile
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path
from bootstrap_r3 import HERE, ROOT
from gates import INV, EVIDENCE, require, digest
from reconstruct import sha
from audit_history import audit
from evaluation import block_overlap
from sidecar import normalize_reply

def source_audit(questions=()):
    base=ROOT/"vincent/neural_fusion"
    hashes={}
    def read(name):
        path=base/(name+".json")
        hashes[path.name]=sha(path)
        return json.loads(path.read_bytes())
    def indexed(rows,expected):
        d={x["repo"]:x for x in rows}
        require(len(rows)==len(d) and set(d)==set(expected),"universe drift")
        return d
    terms=indexed(read("active_source_terms_summary_2026-12-13")["sources"],[x["repo"] for x in INV["sources"]])
    cards=indexed(read("resolved_source_review_receipt_2026-12-13")["cards"],INV["datasets"])
    ds=indexed(read("dataset_evidence_receipt_2026-12-13")["sources"],INV["datasets"])
    indexed(read("frontier_dataset_registry")["datasets"],INV["datasets"])
    peers=[dict(id=s["id"],repo=s["repo"],revision=s["revision"],blocks=s["blocks"],
                declared=terms[s["repo"]].get("declared_license"),status=terms[s["repo"]]["status"])
           for s in INV["sources"]]
    data=[dict(repo=k,revision=cards[k].get("revision"),declared=cards[k].get("license_declared"),
               triage=ds[k]["triage"],training_approved=cards[k].get("training_approved"))
          for k in INV["datasets"]]
    require(not any(row["training_approved"] for row in data),"recheck admission")
    hist=json.loads((EVIDENCE/"history.json").read_text())
    r=read("V9B_RECOVERY_LIVE_RECEIPT")["provider"]["report"]
    require(all(sha(base/k)==h for k,h in hist["sha256"].items()),"historical drift")
    require(r["checkpoint"]["manifest_sha256"]==INV["parent"] and r["quality"]["overall"]==hist["overall"][-1],"parent")
    fam={k:[v["v9b_correct"],v["tested"]] for k,v in r["quality"]["families"].items()}
    interface={}
    def inspect(tasks,past,dev,extract,env):
        require(Counter(t["family"] for t in tasks)=={k:v[1] for k,v in fam.items()},"panel families")
        block_overlap(questions,[*past,*(q["prompt"] for rows in dev.values() for q in rows)])
        ctx=dict(env,re=re,Decimal=Decimal,InvalidOperation=InvalidOperation)
        extract("vincent_native/pilot_acceptance",{"numeric_answer"},ctx)
        score=extract("paired_checkpoint_eval",{"canonical_hash","score_pairs"},ctx)["score_pairs"]
        # Deliberate interface corruptions on fresh numbers. No historical expected value is used.
        from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
        tok=VincentNeutralTokenizer([])
        fixtures=[]; raw=[]; canonical=[]; shuffled=[]
        def reply(s):
            ids=tok.encode(s)
            require(tok.decode(ids)==s,"byte round trip")
            return dict(generated_ids=ids,generated_text=s)
        for g,fmt in enumerate(("ANSWER: {}","{}","Answer: {}","ANSWER: {} units",
                                "ANSWER: {0}\nANSWER: {0}","ANSWER: {}","The result is {}","{}")):
            for j in range(16):
                y=2101+16*g+j
                emitted=str(y+int(g in (5,7)))
                s=fmt.format(emitted)
                fixtures.append(dict(id=str(y),panel="interface",family=str(g),expected=str(y)))
                raw.append(reply(s))
                repair=re.fullmatch(r"(?:Answer:\s*)?([+-]?\d+(?:\.\d+)?)",s)
                canonical.append(reply(normalize_reply(s) or s))
                shuffled.append(reply("ANSWER: "+str(2101+16*g+(j+1)%16)) if repair else raw[-1])
        report=score(fixtures,raw,canonical)
        interface.update(controlled=report["overall"],per_format=report["families"],
                         shuffled=score(fixtures,raw,shuffled)["overall"],native_inference=False)
    with tempfile.TemporaryDirectory() as tmp:
        result=audit(ROOT,ROOT/"Vincent_V9B_R1.zip",Path(tmp),inspect)
    require(result==json.loads((EVIDENCE/"exclusion.json").read_text()),"R2 reproduction")
    return dict(source_hashes=hashes,peers=peers,datasets=data,admitted=0,
                historical_receipt_only=fam,transfer=r["transfer_diagnostics"]["v9b"],
                checkpoint=r["checkpoint"],public_reproduction=result,interface=interface,
                new_prompts_checked=len(questions),new_prompt_digest=digest(questions))

if __name__=="__main__":
    print(json.dumps(source_audit(),indent=2,sort_keys=True))
