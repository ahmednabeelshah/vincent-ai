"""Generate, blind-check and stage one bounded frontier batch per hour.
Called only from the existing native workflow, never from an untrusted PR.
Git commit/push is handled by the workflow; no secret or private model data is input.
"""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, urllib.request
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vincent.datafactory.shared_runtime import (AdmissionError, GitCAS, SharedQuota, Novelty, enabled)
from vincent.datafactory.frontier_verifier import FRONTIER_DOMAINS, verify_example, _run_sandboxed_python
from vincent.external_coding.client import assert_public_text

MODEL="deepseek-v4.1-flash"
URL="https://inferaft.com/v1/chat/completions"
PENDING="frontier_pending.jsonl"
MANIFEST="verification_manifest.json"

def call(ledger, messages, key, cap):
    payload={"model":MODEL,"messages":messages,"max_tokens":cap,"temperature":0.3,
             "response_format":{"type":"json_object"}}
    assert_public_text(json.dumps(messages),"public dataset prompt")
    def send():
        req=urllib.request.Request(URL,data=json.dumps(payload).encode(),method="POST",
              headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        with urllib.request.urlopen(req,timeout=150) as r:return json.load(r)
    response=ledger.invoke("dataset",payload,send)
    return json.loads(response["choices"][0]["message"]["content"])

def claim_hour(store, hour):
    def update(old):
        if int(old.get("hour",-1))>=hour:return old,False
        return {"hour":hour},True
    return store.change("frontier_dataset_hour.json",update,create=True)

def stage_records(directory, records, batch_size=500):
    directory=Path(directory); manifest_path=directory/MANIFEST
    manifest=json.loads(manifest_path.read_text())
    pp=directory/PENDING
    pending=[json.loads(line) for line in pp.read_text().splitlines() if line.strip()] if pp.exists() else []
    if len(pending)>=batch_size: raise AdmissionError("invalid pending state")
    pending.extend(records); finalized=[]
    while len(pending)>=batch_size:
        batch=pending[:batch_size]; pending=pending[batch_size:]
        n=max(int(x["file"].split("_")[1].split(".")[0]) for x in manifest["batches"])+1
        path=directory/f"batch_{n}.jsonl"
        data="".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in batch).encode()
        with path.open("xb") as f:f.write(data)
        manifest["batches"].append({"file":path.name,"count":len(batch),
            "sha256":hashlib.sha256(data).hexdigest(),"verification":"blind_same_model_executable",
            "source":"inferaft:deepseek-v4.1-flash"})
        manifest["total"]+=len(batch)
        for field,key in (("domains","domain"),("families","task")):
            c=Counter(manifest.get(field,{}));c.update(str(r.get(key,"unknown")) for r in batch)
            manifest[field]=dict(c)
        finalized.append(path.name)
    if records:
        pp.write_text("".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in pending))
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    return finalized,len(pending)

def run(directory):
    if not enabled() or os.environ.get("VINCENT_FRONTIER_DATASET_ENABLED")!="true":
        return {"status":"DISABLED"}
    if not os.environ.get("INFERAFT_API_KEY"):return {"status":"NO_KEY"}
    # Fail before spending tokens if the OS sandbox cannot execute.
    ok,out,_=_run_sandboxed_python("print(130+7)")
    if not ok or out!="137":return {"status":"SANDBOX_UNAVAILABLE"}
    store=GitCAS(); ledger=SharedQuota(store); novelty=Novelty(directory,store)
    hour=int(time.time())//3600
    if not claim_hour(store,hour):return {"status":"HOURLY_ALREADY_CLAIMED"}
    domain=FRONTIER_DOMAINS[hour%len(FRONTIER_DOMAINS)]
    key=os.environ["INFERAFT_API_KEY"]
    raw=call(ledger,[{"role":"system","content":"Return JSON only. Create original advanced, multi-step, precisely specified academic exercises with checkable answers. No trivial template changes or unsafe tasks. Every response must show a complete derivation and end with Final answer: followed by its answer. Schema: {\"examples\":[{\"prompt\":\"...\",\"response\":\"...\",\"answer\":123,\"task\":\"short_family\"}]}."},
        {"role":"user","content":f"Create up to 12 distinct hard {domain} exercises. Use different mathematical or computational structures. For debugging include buggy_code and fixed_code."}],key,16384)
    rows=[]
    for x in raw.get("examples",[])[:12]:
        if isinstance(x,dict) and isinstance(x.get("prompt"),str) and 40<=len(x["prompt"])<=5000:
            rows.append(x)
    if not rows:return {"status":"NO_CANDIDATES"}
    # Blind second call: neither the proposed answers nor the worked solutions
    # are disclosed. Same model means correlated checks, not independent expert review.
    prompts=[{"id":i,"problem":r["prompt"]} for i,r in enumerate(rows)]
    blind=call(ledger,[{"role":"system","content":"Solve these problems independently. JSON only: {\"checks\":[{\"id\":0,\"verifier_code\":\"Python code computing answer from problem data and printing JSON via print(json.dumps(answer))\"}]}. Do not hardcode results. Omit anything you cannot solve with a genuine computation. Only math, fractions, itertools, collections, json imports."},
        {"role":"user","content":json.dumps(prompts,ensure_ascii=False)}],key,16384)
    checks={x["id"]:x["verifier_code"] for x in blind.get("checks",[]) if isinstance(x,dict) and type(x.get("id")) is int and root_code(x.get("verifier_code"))}
    accepted=[]
    for i,row in enumerate(rows):
        if i not in checks:continue
        candidate={**row,"domain":domain,"verifier_code":checks[i]}
        r=verify_example(candidate)
        if not r.passed:continue
        if not novelty.claim(row["prompt"]):continue
        accepted.append({"id":hashlib.sha256(row["prompt"].encode()).hexdigest()[:24],
            "domain":domain,"task":str(row.get("task","unknown"))[:80],"difficulty":"unrated_advanced_candidate",
            "prompt":row["prompt"],"response":row["response"],"answer":row["answer"],
            "verification":{"status":"PASS","method":"blind_same_model_executable","difficulty_calibrated":False,
              "verifier_sha256":hashlib.sha256(checks[i].encode()).hexdigest(), "verifier_code":checks[i]},
            "provenance":{"source":"inferaft:deepseek-v4.1-flash","hour":hour}})
    finalized,pending=stage_records(directory,accepted)
    return {"status":"CHECKED","candidates":len(rows),"accepted":len(accepted),"pending":pending,"finalized":finalized}

def root_code(code):
    return isinstance(code,str) and 0<len(code)<=12000

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--data-dir",type=Path,required=True);a=p.parse_args()
    try: print(json.dumps(run(a.data_dir)))
    except AdmissionError as e:print(json.dumps({"status":"QUOTA_OR_STATE_HOLD","reason":str(e)}))
    except Exception as e:
        # Do not print provider response, private data or credentials.
        print(json.dumps({"status":"FAILED","error":type(e).__name__}));raise SystemExit(1)
