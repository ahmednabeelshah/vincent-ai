"""One target tokenizer and one contribution inventory for unified Vincent.

Stage actual immutable training references once. These are NOT model teacher
contributions. Only independently admitted source records can enter joint SFT;
no training or full checkpoint claim is made by this staging operation.
"""
import argparse, collections, gzip, hashlib, json, os, re
from pathlib import Path
from .fusion_architecture import blueprint
from .build_trading_corpus import normalized,digest
from .student_execution import plan,REPO,REV,file_hash
ROOT=Path(__file__).parent
HEX=re.compile(r"[a-f0-9]{64}")
MAX_CONTEXT=2048
DATE="2026-12-13"
def manifest():
    bp=blueprint()
    base=plan()
    rows=bp["models"]
    if len(rows)!=27 or len(bp["datasets"])!=29 or len(bp["pair_screen"])!=351:raise ValueError("Scope drift")
    models=[{"repo":r["repo"],"revision":r["revision"],"route":"backbone_candidate" if r["repo"]==REPO else "verified_weight_or_response_contribution", "contribution_admitted":False} for r in rows]
    if len({m["repo"] for m in models})!=27 or sum(m["route"]=="backbone_candidate" and m["revision"]==REV for m in models)!=1:raise ValueError("Backbone identity")
    return {"schema":"vincent-joint-student-v1","target":{"repo":REPO,"revision":REV,"selection":"provisional","weight_bytes":base["total_weight_bytes"],"format":base["format"],"index_sha256":base["index_sha256"],"config_sha256":base["config_sha256"]},"models":models,"datasets":bp["datasets"],"single_tokenizer":True,"single_training_target":True,"individual_source_training":False,"external_inference_router":False,"all_source_coverage_required_for_final_claim":True,"full_model_integration_verified":False,"training_ready":False}
def encode_chat(tokenizer,messages,limit=MAX_CONTEXT):
    if not isinstance(messages,list) or len(messages)!=2 or [m.get("role") for m in messages]!=["user","assistant"] or any(not isinstance(m.get("content"),str) or not m["content"].strip() for m in messages):raise ValueError("Chat schema")
    # GPT-OSS Harmony template's generation prompt is the exact prefix of the
    # completed chat; never guess loss boundaries or truncate completions.
    def tokens(msg,gen):
        rendered=tokenizer.apply_chat_template(msg,tokenize=False,add_generation_prompt=gen,date_string=DATE)
        return tokenizer.encode(rendered,add_special_tokens=False)
    prompt=tokens(messages[:1],True);full=tokens(messages,False)
    if not prompt or len(full)<=len(prompt) or full[:len(prompt)]!=prompt:raise ValueError("Assistant boundary not established")
    if len(full)>limit:return None
    labels=[-100]*len(prompt)+full[len(prompt):]
    return {"input_ids":full,"labels":labels,"prompt_tokens":len(prompt),"supervised_tokens":len(full)-len(prompt)}
def stage(prior,out):
    from transformers import AutoTokenizer
    prior=Path(prior);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    saved=json.loads((ROOT/"structured_split_receipt_2026-12-13.json").read_text())
    receipt=json.loads((prior/"receipt.json").read_text())
    source=prior/"reference-structured-clean.jsonl"
    if receipt["status"]!="STRUCTURED_REFERENCE_SPLIT_REPAIRED" or file_hash(source)!=saved["output_sha256"] or receipt["output_sha256"]!=saved["output_sha256"] or receipt["counts"]["retained"]!=30509:raise ValueError("Prior artifact identity")
    t=AutoTokenizer.from_pretrained(REPO,revision=REV,trust_remote_code=False)
    plan=manifest()
    template_hash=digest(t.chat_template)
    seen=set();counts=collections.Counter();tokens=collections.Counter();oversize=0;h=hashlib.sha256()
    with gzip.GzipFile(filename=str(out/"reference-tokens.jsonl.gz"),mode="wb",mtime=0) as f:
        for line in source.open(encoding="utf-8"):
            row=json.loads(line);msg=row["messages"];prov=row["provenance"]
            key=digest(normalized(msg[0]["content"]))
            if row["id"]!=key or key in seen or prov["split"]!="train" or prov["source_kind"] not in ("synthetic_reference","verified_real_reference"):raise ValueError("Reference identity/provenance")
            seen.add(key)
            encoded=encode_chat(t,msg)
            if encoded is None:oversize+=1;continue
            record={"id":key,"source_kind":prov["source_kind"],"provenance":prov,**encoded}
            raw=(json.dumps(record,sort_keys=True,separators=(",",":"))+"\n").encode()
            f.write(raw);h.update(raw);counts[prov["source_kind"]]+=1
            tokens["total"]+=len(encoded["input_ids"]);tokens["supervised"]+=encoded["supervised_tokens"];tokens["masked"]+=encoded["prompt_tokens"]
    if len(seen)!=30509 or sum(counts.values())+oversize!=len(seen) or not counts or tokens["total"]!=tokens["supervised"]+tokens["masked"]:raise ValueError("Corpus reconciliation")
    result={"status":"UNIFIED_STUDENT_REFERENCE_INPUTS_STAGED","target":plan["target"],"models_retained":len(plan["models"]),"datasets_retained":len(plan["datasets"]),"source_model_contributions_admitted":0,"external_datasets_admitted":0,"reference_rows":len(seen),"staged_rows":sum(counts.values()),"oversize_rows_held":oversize,"counts":dict(counts),"tokens":dict(tokens),"tokenizer_vocab_size":len(t),"chat_template_sha256":template_hash,"max_context":MAX_CONTEXT,"reference_source_sha256":saved["output_sha256"],"staged_payload_sha256":h.hexdigest(),"staged_gzip_sha256":file_hash(out/"reference-tokens.jsonl.gz"),"semantic_contamination_verified":False,"trainable_checkpoint_present":False,"training_performed":False}
    (out/"manifest.json").write_text(json.dumps(plan,indent=2))
    (out/"receipt.json").write_text(json.dumps(result,indent=2))
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();print(json.dumps(stage(a.prior,a.out),indent=2))
