# Databricks notebook source
# MAGIC %pip install "huggingface_hub>=0.34,<2"
# COMMAND ----------
import json, hashlib, re, os, tempfile, shutil, time
from pathlib import Path, PurePosixPath
from huggingface_hub import HfApi, hf_hub_download
ROWS = json.loads("[{\"id\":\"mistral.ministral-3-3b-instruct\",\"repo\":\"mistralai/Ministral-3-3B-Instruct-2512\",\"kind\":\"model\",\"revision\":\"d07744a1b69c36ce86636d90ac03c7ca710d40d4\"},{\"id\":\"zai.glm-5\",\"repo\":\"zai-org/GLM-5\",\"kind\":\"model\"},{\"id\":\"deepseek.v3.2\",\"repo\":\"deepseek-ai/DeepSeek-V3.2\",\"kind\":\"model\"},{\"id\":\"moonshotai.kimi-k2-thinking\",\"repo\":\"moonshotai/Kimi-K2-Thinking\",\"kind\":\"model\"},{\"id\":\"openai.gpt-oss-120b\",\"repo\":\"openai/gpt-oss-120b\",\"kind\":\"model\"},{\"id\":\"zai.glm-4.7\",\"repo\":\"zai-org/GLM-4.7\",\"kind\":\"model\"},{\"id\":\"deepseek.v3.1\",\"repo\":\"deepseek-ai/DeepSeek-V3.1\",\"kind\":\"model\"},{\"id\":\"qwen.qwen3-235b-a22b-2507\",\"repo\":\"Qwen/Qwen3-235B-A22B-Instruct-2507\",\"kind\":\"model\"},{\"id\":\"mistral.magistral-small-2509\",\"repo\":\"mistralai/Magistral-Small-2509\",\"kind\":\"model\"},{\"id\":\"nvidia.nemotron-super-3-120b\",\"repo\":\"nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16\",\"kind\":\"model\"},{\"id\":\"zai.glm-4.6\",\"repo\":\"zai-org/GLM-4.6\",\"kind\":\"model\"},{\"id\":\"qwen.qwen3-32b\",\"repo\":\"Qwen/Qwen3-32B\",\"kind\":\"model\"},{\"id\":\"qwen.qwen3-coder-next\",\"repo\":\"Qwen/Qwen3-Coder-Next\",\"kind\":\"model\"},{\"id\":\"qwen.qwen3-coder-480b-a35b-instruct\",\"repo\":\"Qwen/Qwen3-Coder-480B-A35B-Instruct\",\"kind\":\"model\"},{\"id\":\"mistral.devstral-2-123b\",\"repo\":\"mistralai/Devstral-2-123B-Instruct-2512\",\"kind\":\"model\"},{\"id\":\"minimax.minimax-m2.5\",\"repo\":\"MiniMaxAI/MiniMax-M2.5\",\"kind\":\"model\"},{\"id\":\"minimax.minimax-m2.1\",\"repo\":\"MiniMaxAI/MiniMax-M2.1\",\"kind\":\"model\"},{\"id\":\"minimax.minimax-m2\",\"repo\":\"MiniMaxAI/MiniMax-M2\",\"kind\":\"model\"},{\"id\":\"qwen.qwen3-coder-30b-a3b-instruct\",\"repo\":\"Qwen/Qwen3-Coder-30B-A3B-Instruct\",\"kind\":\"model\"},{\"id\":\"moonshotai.kimi-k2.5\",\"repo\":\"moonshotai/Kimi-K2.5\",\"kind\":\"model\"},{\"id\":\"mistral.mistral-large-3-675b-instruct\",\"repo\":\"mistralai/Mistral-Large-3-675B-Instruct-2512\",\"kind\":\"model\"},{\"id\":\"google.gemma-3-27b-it\",\"repo\":\"google/gemma-3-27b-it\",\"kind\":\"model\"},{\"id\":\"qwen.qwen3-next-80b-a3b-instruct\",\"repo\":\"Qwen/Qwen3-Next-80B-A3B-Instruct\",\"kind\":\"model\"},{\"id\":\"openai.gpt-oss-20b\",\"repo\":\"openai/gpt-oss-20b\",\"kind\":\"model\"},{\"id\":\"zai.glm-4.7-flash\",\"repo\":\"zai-org/GLM-4.7-Flash\",\"kind\":\"model\"},{\"id\":\"mistral.ministral-3-14b-instruct\",\"repo\":\"mistralai/Ministral-3-14B-Instruct-2512\",\"kind\":\"model\"},{\"id\":\"google.gemma-3-12b-it\",\"repo\":\"google/gemma-3-12b-it\",\"kind\":\"model\"},{\"id\":\"nvidia.nemotron-nano-3-30b\",\"repo\":\"nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16\",\"kind\":\"model\"},{\"id\":\"nvidia.nemotron-nano-12b-v2\",\"repo\":\"nvidia/NVIDIA-Nemotron-Nano-12B-v2\",\"kind\":\"model\"},{\"id\":\"mistral.ministral-3-8b-instruct\",\"repo\":\"mistralai/Ministral-3-8B-Instruct-2512\",\"kind\":\"model\"},{\"id\":\"nvidia.nemotron-nano-9b-v2\",\"repo\":\"nvidia/NVIDIA-Nemotron-Nano-9B-v2\",\"kind\":\"model\"},{\"id\":\"google.gemma-3-4b-it\",\"repo\":\"google/gemma-3-4b-it\",\"kind\":\"model\"},{\"id\":\"qwen.qwen3-vl-235b-a22b-instruct\",\"repo\":\"Qwen/Qwen3-VL-235B-A22B-Instruct\",\"kind\":\"model\"},{\"id\":\"writer.palmyra-vision-7b\",\"repo\":\"Writer/palmyra-vision\",\"kind\":\"model\"},{\"id\":\"moonshotai.kimi-k3.1-pro\",\"repo\":\"moonshotai/Kimi-K3.1-Pro\",\"kind\":\"model\"},{\"id\":\"moonshotai.kimi-k3\",\"repo\":\"moonshotai/Kimi-K3\",\"kind\":\"model\"},{\"id\":\"zai-org.glm-5.3\",\"repo\":\"zai-org/GLM-5.3\",\"kind\":\"model\"},{\"id\":\"deepseek-ai.deepseek-v4.1-flash-1017\",\"repo\":\"deepseek-ai/DeepSeek-V4.1-Flash-1017\",\"kind\":\"model\"},{\"id\":\"manusagents.gpt-5.5-gemini-3.1-pro-grok-4-claude-fable-5-mythos-5-qwen-3.7-max-and-more-distillation-dataset\",\"repo\":\"Manusagents/GPT-5.5-Gemini-3.1-Pro-Grok-4-Claude-Fable-5-Mythos-5-Qwen-3.7-Max-and-more-Distillation-Dataset\",\"kind\":\"dataset\"},{\"id\":\"resmp-dev.fable-gpt-5.5-distillation-traces\",\"repo\":\"RESMP-DEV/Fable-GPT-5.5-Distillation-Traces\",\"kind\":\"dataset\"},{\"id\":\"attentionallyouneed.vibe-coding-claude-fable-5\",\"repo\":\"attentionAllYouNeed/Vibe-Coding-Claude-Fable-5\",\"kind\":\"dataset\"},{\"id\":\"open-thoughts.openthoughts3-1.2m\",\"repo\":\"open-thoughts/OpenThoughts3-1.2M\",\"kind\":\"dataset\"},{\"id\":\"nvidia.openmathreasoning\",\"repo\":\"nvidia/OpenMathReasoning\",\"kind\":\"dataset\"},{\"id\":\"nvidia.opencodereasoning\",\"repo\":\"nvidia/OpenCodeReasoning\",\"kind\":\"dataset\"},{\"id\":\"nvidia.llama-nemotron-post-training-dataset\",\"repo\":\"nvidia/Llama-Nemotron-Post-Training-Dataset\",\"kind\":\"dataset\"}]")
ROOT = Path("/Volumes/workspace/default/vincent_checkpoints/neural_fusion")
STATE = ROOT / "_sequential_v1"
MAX_TOTAL = 25_000_000_000_000
MAX_ITEM = 5_000_000_000_000
LICENSES = {"apache-2.0","mit","bsd-2-clause","bsd-3-clause","cc0-1.0","cc-by-4.0","cc-by-sa-4.0","odc-by","odc-by-1.0","cdla-permissive-2.0","mpl-2.0","isc","unlicense","cc-by-3.0"}
api = HfApi()
dbutils.widgets.text("ITEM", "preflight")
item = dbutils.widgets.get("ITEM")
if not ROOT.is_dir():
    raise RuntimeError("Existing authorized Volume missing")
STATE.mkdir(exist_ok=True)
def write_json(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True))
    # Volume rename may not be atomic: receipt is revalidated on reuse.
    os.replace(tmp, path)
def safe_file(name):
    p = PurePosixPath(name)
    return bool(name) and not p.is_absolute() and ".." not in p.parts and "\\" not in name and not any(x in {".git",".cache"} for x in p.parts)
def checksum(path, method):
    h = hashlib.sha256() if method == "sha256" else hashlib.sha1()
    if method == "git-sha1":
        h.update(("blob %d\0" % path.stat().st_size).encode())
    with path.open("rb") as f:
        for block in iter(lambda:f.read(8*1024*1024),b""):
            h.update(block)
    return h.hexdigest()
def metadata(row):
    info=api.repo_info(row["repo"], repo_type=row["kind"], revision=row.get("revision"), files_metadata=True, token=False)
    if getattr(info,'private',False) or getattr(info,'gated',False):
        return {**row,"status":"HELD_ACCESS"}
    lic=getattr(info.card_data,"license",None)
    if not isinstance(lic,str) or (lic.lower() not in LICENSES and not (lic.lower()=="kimi-k3" and row["repo"] in {"moonshotai/Kimi-K3","moonshotai/Kimi-K3.1-Pro"})):
        return {**row,"revision":info.sha,"license":lic,"status":"HELD_LICENSE_REVIEW"}
    if not re.fullmatch(r"[0-9a-f]{40}",info.sha or ""):
        raise ValueError("Invalid revision")
    if row.get("revision") and info.sha != row["revision"]:
        raise ValueError("Pinned revision mismatch")
    files=[]
    for s in info.siblings or []:
        name=s.rfilename
        if name==".gitattributes": continue
        if not safe_file(name): raise ValueError("Unsafe path")
        if type(s.size) is not int or s.size < 0: raise ValueError("Unknown size")
        sha=getattr(getattr(s,"lfs",None),"sha256",None)
        blob=getattr(s,"blob_id",None)
        if sha and re.fullmatch(r"[0-9a-f]{64}",sha): method,expected="sha256",sha
        elif blob and re.fullmatch(r"[0-9a-f]{40}",blob) and not getattr(s,"lfs",None): method,expected="git-sha1",blob
        else: raise ValueError("Publisher checksum unavailable: "+name)
        files.append({"path":name,"bytes":s.size,"method":method,"expected":expected})
    if not files: raise ValueError("Empty repository")
    if row["kind"]=="model" and not any(x["path"].endswith((".safetensors",".bin",".pth",".pt",".gguf")) for x in files): raise ValueError("No weights")
    return {**row,"revision":info.sha,"license":lic,"files":files,"bytes":sum(x["bytes"] for x in files),"status":"READY"}
def valid(path,f):
    return path.is_file() and path.stat().st_size==f["bytes"] and checksum(path,f["method"])==f["expected"]
def output(value):
    print(json.dumps(value))
    dbutils.notebook.exit(json.dumps(value,separators=(",",":")))
if item=="preflight":
    p=STATE/"plan.json"
    if p.is_file():
        plan=json.loads(p.read_text())
        if plan["rows_source"]!=ROWS: raise ValueError("Existing plan differs")
    else:
        plan={"rows_source":ROWS,"items":[],"max_total":MAX_TOTAL}
        for row in ROWS:
            try: record=metadata(row)
            except Exception as e:
                record={**row,"status":"HELD_METADATA","reason":type(e).__name__}
            if record.get("bytes",0)>MAX_ITEM: record["status"]="HELD_ITEM_SIZE"
            plan["items"].append(record)
        plan["total_bytes"]=sum(x.get("bytes",0) for x in plan["items"] if x["status"]=="READY")
        if plan["total_bytes"]>MAX_TOTAL: raise ValueError("Queue exceeds fixed 25 TB payload ceiling; no new downloads")
        write_json(p,plan)
    if plan["total_bytes"]>MAX_TOTAL: raise ValueError("Queue exceeds cap")
    output({"status":"PREFLIGHT_COMPLETE","total_bytes":plan["total_bytes"],"ready":sum(x["status"]=="READY" for x in plan["items"]),"held":sum(x["status"]!="READY" for x in plan["items"])})
if item=="summary":
    records=[json.loads((STATE/("%03d.json"%i)).read_text()) for i in range(len(ROWS))]
    final={"status":"COMPLETE" if all(r["verified"] for r in records) else "PARTIAL_HELD","verified":sum(r["verified"] for r in records),"held":sum(not r["verified"] for r in records),"bytes_verified":sum(r.get("bytes",0) for r in records if r["verified"]),"items":[{k:v for k,v in r.items() if k!="files"} for r in records]}
    write_json(STATE/"summary.json",final)
    output(final)
if not re.fullmatch(r"[0-9]{3}",item): raise ValueError("Invalid fixed task")
index=int(item)
plan=json.loads((STATE/"plan.json").read_text())
if plan["rows_source"]!=ROWS or plan["total_bytes"]>MAX_TOTAL or not 0<=index<len(ROWS): raise ValueError("Plan mismatch")
row=plan["items"][index]
if row["id"]!=ROWS[index]["id"] or row["repo"]!=ROWS[index]["repo"]: raise ValueError("Item mismatch")
receipt_path=STATE/(item+".json")
if row["status"]!="READY":
    receipt={"id":row["id"],"repo":row["repo"],"status":row["status"],"verified":False}
    write_json(receipt_path,receipt);output(receipt)
dest=(ROOT / row["id"] if row["kind"]=="model" else ROOT/"datasets"/row["id"])/row["revision"]
dest.mkdir(parents=True,exist_ok=True)
for f in row["files"]:
    if not safe_file(f["path"]): raise ValueError("Unsafe file")
    target=dest/f["path"]
    if valid(target,f): continue
    if target.exists(): raise ValueError("Existing invalid file preserved: "+f["path"])
    target.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="vincent-download-") as temp:
        if shutil.disk_usage(temp).free < f["bytes"] + 512*1024*1024: raise RuntimeError("Insufficient local scratch for file")
        local=Path(hf_hub_download(row["repo"],filename=f["path"],repo_type=row["kind"],revision=row["revision"],local_dir=temp,token=False))
        if not valid(local,f): raise ValueError("Publisher checksum mismatch")
        part=target.with_name(target.name+".vincent-part")
        if part.exists(): part.unlink()
        shutil.copyfile(local,part)
        if not valid(part,f): raise ValueError("Volume checksum mismatch")
        os.replace(part,target)
        if not valid(target,f): raise ValueError("Final Volume checksum mismatch")
    print("VERIFIED",row["id"],f["path"],f["bytes"],flush=True)
receipt={"id":row["id"],"repo":row["repo"],"revision":row["revision"],"kind":row["kind"],"license":row["license"],"bytes":row["bytes"],"files":row["files"],"status":"VERIFIED_OFFLINE","verified":True,"training_approved":False}
write_json(receipt_path,receipt)
output({k:v for k,v in receipt.items() if k!="files"})
