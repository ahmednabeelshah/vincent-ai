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
    from .neutral_fusion import manifest as neutral_manifest
    return neutral_manifest()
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
    raise RuntimeError('Source-specific student staging retired; use model-neutral fusion')
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--prior",required=True);p.add_argument("--out",required=True);a=p.parse_args();print(json.dumps(stage(a.prior,a.out),indent=2))
