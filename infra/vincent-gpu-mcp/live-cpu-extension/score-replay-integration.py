"""End-to-end execution of exact deployed notebook source with synthetic replies.
No accuracy claim: real frozen set, synthetic replies/losses and clean test-only training input.
"""
import gzip, hashlib, json, os, runpy, sys, tempfile
from pathlib import Path

repo=Path(sys.argv[1]).resolve()
notebook=Path(sys.argv[2]).resolve()
ev=repo/"data/quant/eval/frozen_test_v1"
items=[json.loads(line)["item"] for line in (ev/"items.jsonl").read_text().splitlines() if line.strip()]
assert len(items)==480 and len({i["id"] for i in items})==480
train=repo/"data/quant/corpus_v1/train_chat.jsonl.gz"
train.parent.mkdir(parents=True,exist_ok=True)
with gzip.open(train,"wt",encoding="utf-8") as f:
    f.write(json.dumps({"prompt":"Describe the botanical features of a fern.","response":"Leaves develop from fronds."})+"\n")
digest=lambda b:hashlib.sha256(b).hexdigest()
manifest="57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4"
with tempfile.TemporaryDirectory(prefix="vincent-e2e-") as scratch:
    root=Path(scratch)/"checkpoint"
    source=root/"quality_gate"
    source.mkdir(parents=True)
    def put(p,d): p.write_text(json.dumps(d),encoding="utf-8")
    put(source/"test_evaluation_lock.json",{"manifest_sha256":manifest,"checkpoint":"ckpt-00000900-fixture","eval_set_dir":str(ev),"config_hash":"fixture"})
    put(root/"selection_log.json",{"schema":"vincent.quant.selection_log/v1","no_selection":True,"decisions":[]})
    initial={}
    for name,n in zip(("candidate_replies.jsonl","base_replies.jsonl","candidate_losses.jsonl","base_losses.jsonl"),(480,246,0,0)):
        rows=[{"item":i["id"],**({"loss":1.0} if "losses" in name else {"text":"ANSWER: 0"})} for i in items]
        encode=lambda rs:"".join(json.dumps(r)+"\n" for r in rs).encode()
        prefix=encode(rows[:n])
        (source/name).write_bytes(prefix)
        initial[name]={"bytes":len(prefix),"sha256":digest(prefix),"rows":n}
        if n<480:
            payload=encode(rows[n:])
            chunks=(source/name).with_suffix(".chunks"); chunks.mkdir()
            (chunks/(digest(payload)+".jsonl")).write_bytes(payload)
    put(source/"rtx_evaluation_execution_scalar_v2.json",{"binding":{"checkpoint":manifest},"plan":{"gen":"scalar","loss":"scalar"},"initial":initial})
    before={str(p.relative_to(root)):digest(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    class Widgets:
        def text(self,*args): pass
        def get(self,k): return {"REPO_ROOT":str(repo),"CKPT_DEST":str(root),"EVAL_SET_DIR":str(ev)}[k]
    class Notebook:
        result=None
        def exit(self,value): self.result=json.loads(value)
    class DB:
        widgets=Widgets()
        notebook=Notebook()
    db=DB()
    runpy.run_path(str(notebook),init_globals={"dbutils":db})
    report=db.notebook.result
    assert report["published"] and report["status"]=="SCORED",report
    assert all(n==480 for n in report["rows"].values()) and len(report["rows"])==4
    assert len(report["checks"])==9
    paired=report["checks"]["paired_accuracy_gain"]
    assert paired["n"]==480 and paired["base_correct"]==paired["candidate_correct"]
    assert report["promotable"] is False
    dest=Path(report["output_dir"])
    published=json.loads((dest/"PUBLISHED.json").read_text())
    assert {"recovery_receipt.json","gate_report.json","base/journal.jsonl","candidate/journal.jsonl"}<=set(published["files"])
    for rel,sha in published["files"].items(): assert digest((dest/rel).read_bytes())==sha
    assert before=={str(p.relative_to(root)):digest(p.read_bytes()) for p in root.rglob("*") if p.is_file()}
    print("PASS: exact notebook, 480 synthetic pairs, all nine gates, immutable source, publication checksums; not model accuracy")
