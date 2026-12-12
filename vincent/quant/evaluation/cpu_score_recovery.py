"""CPU-only replay of complete Step 10 journals; no inference or training."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from . import notebook_api as NBA, datasets as D, rtx_eval_resume as RX

MANIFEST="57d87b32fb7504cdc783a912a5688b0b3114356d0d021b02a7e268d16d06f4e4"

def recover(checkpoint_root, eval_set_dir, train_path, output):
    root=Path(checkpoint_root).resolve()
    source=root/"quality_gate"
    output=Path(output).resolve()
    if output==root or root in output.parents:
        raise ValueError("Use a separate output directory; preserve checkpoint tree")
    lock=json.loads((source/"test_evaluation_lock.json").read_text(encoding="utf-8"))
    if lock.get("manifest_sha256")!=MANIFEST or not str(lock.get("checkpoint","")).startswith("ckpt-00000900-"):
        raise ValueError("Step 900 lock mismatch")
    if Path(lock["eval_set_dir"]).resolve()!=Path(eval_set_dir).resolve():
        raise ValueError("Frozen evaluation path mismatch")
    es=D.load_eval_set(Path(eval_set_dir))
    ids={i.id for i in es.items()}
    if len(ids)!=480 or len(es.items())!=480 or es.manifest.get("split")!="test":
        raise ValueError("Frozen test identity mismatch")
    plan=json.loads((source/"rtx_evaluation_execution_scalar_v2.json").read_text(encoding="utf-8"))
    if plan.get("binding",{}).get("checkpoint")!=MANIFEST or plan.get("plan")!={"gen":"scalar","loss":"scalar"}:
        raise ValueError("Scalar execution binding mismatch")
    ledgers={}
    for name in RX.FILES:
        p=source/name
        raw,rows=RX.read_records(p)
        prefix=plan["initial"][name]
        if {"bytes":len(raw),"sha256":RX.digest(raw),"rows":len(rows)}!=prefix:
            raise ValueError("Preserved prefix mismatch")
        payload,complete=RX.journal_records(p)
        if set(complete)!=ids:
            raise ValueError("Incomplete or mismatched ledger: "+name)
        ledgers[name]=(payload,complete)
    output.mkdir(parents=True,exist_ok=False)
    with TemporaryDirectory(prefix="vincent-cpu-replay-") as temp:
        paths={}
        for name,(payload,_) in ledgers.items():
            p=Path(temp)/name
            p.write_bytes(payload)
            paths[name]=p
        result=NBA.evaluate_candidate(eval_set_dir=Path(eval_set_dir),train_paths=[Path(train_path)],
            selection_log_path=root/"selection_log.json",base_replies=paths[RX.FILES[1]],
            candidate_replies=paths[RX.FILES[0]],out_dir=output,model="Qwen/Qwen3-32B",revision=lock["config_hash"],
            losses_base=ledgers[RX.FILES[3]][1],losses_candidate=ledgers[RX.FILES[2]][1])
    receipt={"source_manifest":MANIFEST,"ledger_sha256":{n:RX.digest(v[0]) for n,v in ledgers.items()},
             "rows":{n:len(v[1]) for n,v in ledgers.items()},"gpu_repeated":False,"training_repeated":False,"result":result}
    (output/"recovery_receipt.json").write_text(json.dumps(receipt,indent=2,default=str)+"\n",encoding="utf-8")
    return receipt

if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("checkpoint_root","eval_set_dir","train_path","output"):
        p.add_argument(name,type=Path)
    print(json.dumps(recover(**vars(p.parse_args())),default=str))
