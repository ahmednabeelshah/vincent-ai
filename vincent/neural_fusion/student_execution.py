"""Dedicated pinned GPT-OSS-120B execution candidate, not an MCP submission path."""
import argparse, hashlib, json, os, re, shutil, tempfile, time
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import quote

ROOT=Path(__file__).parent
RECEIPT=ROOT/"student_runtime_receipt_2026-12-13.json"
REPO="openai/gpt-oss-120b"
REV="b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
TOTAL=65248893184
MIN_VRAM=101000000000
SUPPORT_LIMIT=64*1024*1024

def plan():
    p=json.loads(RECEIPT.read_text())["plan"]
    if p["repo"]!=REPO or p["revision"]!=REV or p["format"]!="native MXFP4":raise ValueError("Plan identity mismatch")
    rows=p["weights"]
    if len(rows)!=15 or len({r["file"] for r in rows})!=15 or sum(r["bytes"] for r in rows)!=TOTAL:
        raise ValueError("Weight manifest mismatch")
    for r in rows:
        if not re.fullmatch(r"model-\d+-of-\d+\.safetensors",r["file"]) or type(r["bytes"]) is not int or r["bytes"]<=0 or not re.fullmatch(r"[a-f0-9]{64}",r["sha256"]):
            raise ValueError("Invalid shard metadata")
    return p

def file_hash(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b""):h.update(chunk)
    return h.hexdigest()

def verified(path,record):
    return path.is_file() and not path.is_symlink() and path.stat().st_size==record["bytes"] and file_hash(path)==record["sha256"]

def acquire_file(dest,record,*,opener=urlopen):
    name=record["file"]
    if not re.fullmatch(r"model-\d+-of-\d+\.safetensors",name):
        raise ValueError("Unsafe shard name")
    target=Path(dest)/name
    if target.exists() or target.is_symlink():
        if not verified(target,record):raise RuntimeError("Existing shard mismatch; preserved without overwrite")
        return "REUSED_VERIFIED"
    url="https://huggingface.co/"+REPO+"/resolve/"+REV+"/"+quote(name,safe="")
    temp=None
    try:
        with tempfile.NamedTemporaryFile(dir=dest,prefix="."+name+".",suffix=".partial",delete=False) as f:
            temp=Path(f.name);h=hashlib.sha256();total=0
            with opener(Request(url,headers={"User-Agent":"Vincent-pinned-student/1","Accept-Encoding":"identity"}),timeout=60) as response:
                while True:
                    chunk=response.read(8*1024*1024)
                    if not chunk:break
                    total+=len(chunk)
                    if total>record["bytes"]:raise ValueError("Payload exceeds manifest")
                    h.update(chunk);f.write(chunk)
            if total!=record["bytes"] or h.hexdigest()!=record["sha256"]:raise ValueError("Publisher digest mismatch")
            f.flush();os.fsync(f.fileno())
        # Exclusive creation prevents an accidental overwrite during a concurrent execution.
        # Registry must additionally enforce single active job.
        with temp.open("rb") as src,target.open("xb") as dst:
            shutil.copyfileobj(src,dst,8*1024*1024)
        if not verified(target,record):raise RuntimeError("Durable readback failed")
        return "ACQUIRED_VERIFIED"
    finally:
        if temp is not None:temp.unlink(missing_ok=True)

def preflight():
    import torch, importlib.metadata as im
    if not torch.cuda.is_available():raise RuntimeError("GPU unavailable")
    d=torch.cuda.get_device_properties(0)
    if "RTX PRO 6000" not in d.name or d.total_memory<MIN_VRAM or not torch.cuda.is_bf16_supported():raise RuntimeError("Unexpected GPU")
    versions={n:im.version(n) for n in ("torch","transformers","accelerate","triton","kernels")}
    # Native MXFP4 validation may automatically mark dequantize=True; reject it
    # before full checkpoint loading. Exact GPU runtime is still unverified.
    from transformers import Mxfp4Config
    from transformers.quantizers.quantizer_mxfp4 import Mxfp4HfQuantizer
    q=Mxfp4Config(dequantize=False)
    quantizer=Mxfp4HfQuantizer(q)
    quantizer.validate_environment(device_map={"":0})
    if q.dequantize or getattr(quantizer.quantization_config,"dequantize",True):
        raise RuntimeError("Native MXFP4 unavailable; BF16 fallback forbidden")
    free,total=torch.cuda.mem_get_info()
    if free<TOTAL+12_000_000_000:raise RuntimeError("Insufficient free VRAM for inference reserve")
    return {"gpu":d.name,"vram_bytes":d.total_memory,"free_vram_bytes":free,"versions":versions,"native_quantizer_preflight":True,"model_execution_performed":False}

def acquire_weights(dest):
    p=plan();dest=Path(dest)
    if not dest.is_absolute() or not dest.is_dir() or dest.is_symlink():raise ValueError("Preallocated dedicated storage directory required")
    missing=[r for r in p["weights"] if not (dest/r["file"]).exists()]
    if shutil.disk_usage(dest).free<sum(r["bytes"] for r in missing)+max(r["bytes"] for r in p["weights"])+2*1024**3:raise RuntimeError("Insufficient reported storage")
    receipts=[{"file":r["file"],"status":acquire_file(dest,r)} for r in p["weights"]]
    return {"status":"ALL_WEIGHTS_VERIFIED","bytes":TOTAL,"files":receipts,"inference_performed":False}

def smoke_test(local_root):
    """Run only on registered, reviewed GPU job; no implicit weight/kernel downloads."""
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer,Mxfp4Config
    p=plan();root=Path(local_root)
    if any(not verified(root/r["file"],r) for r in p["weights"]):raise RuntimeError("Incomplete verified weights")
    for name,digest in (("config.json",p["config_sha256"]),("model.safetensors.index.json",p["index_sha256"])):
        if file_hash(root/name)!=digest:raise RuntimeError("Config/index checksum mismatch")
    report=preflight()
    # Reviewed, preinstalled native kernels must be available in offline mode.
    if os.environ.get("HF_HUB_OFFLINE")!="1":raise RuntimeError("Offline runtime required")
    torch.cuda.reset_peak_memory_stats()
    q=Mxfp4Config(dequantize=False)
    start=time.monotonic()
    model=AutoModelForCausalLM.from_pretrained(root,local_files_only=True,trust_remote_code=False,use_safetensors=True,device_map={"":0},quantization_config=q)
    if q.dequantize or getattr(getattr(model.config,"quantization_config",None),"dequantize",False):raise RuntimeError("Unexpected dequantization")
    if not getattr(model,"is_quantized",False):raise RuntimeError("Quantized runtime not established")
    model.eval()
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True,trust_remote_code=False)
    ids=tokenizer.apply_chat_template([{"role":"user","content":"A paper position earns 17 USDT before fees of 3 USDT. What is the net PnL? Reply briefly."}],add_generation_prompt=True,return_tensors="pt")
    if hasattr(ids,"input_ids"):ids=ids.input_ids
    ids=ids.to("cuda")
    if ids.shape[-1]>512:raise RuntimeError("Context exceeds cap")
    with torch.inference_mode():
        result=model.generate(ids,max_new_tokens=64,do_sample=False)
    torch.cuda.synchronize()
    new=result[0,ids.shape[-1]:]
    if not new.numel():raise RuntimeError("No generated tokens")
    return {**report,"status":"INFERENCE_EXECUTED","model_execution_performed":True,"training_performed":False,"generated_tokens":int(new.numel()),"response":tokenizer.decode(new,skip_special_tokens=False),"peak_reserved_bytes":torch.cuda.max_memory_reserved(),"elapsed_seconds":time.monotonic()-start}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",choices=["manifest","preflight","acquire","inference"])
    p.add_argument("--root",type=Path)
    a=p.parse_args()
    if a.stage=="manifest":result=plan()
    elif a.stage=="preflight":result=preflight()
    else:
        if a.root is None:p.error("--root required")
        result=acquire_weights(a.root) if a.stage=="acquire" else smoke_test(a.root)
    print(json.dumps(result,indent=2))
