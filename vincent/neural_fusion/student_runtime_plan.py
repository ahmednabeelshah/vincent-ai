"""Immutable GPT-OSS-120B acquisition manifest; no compute submission."""
import json,re,hashlib
from urllib.parse import quote
from .source_review import get
from .phase1_preflight import MODEL,REV,metadata
MAX_WEIGHTS=70_000_000_000
MIN_VRAM=101_000_000_000
def build_plan():
    m=metadata(MODEL,revision=REV)
    if m.get("private") is not False or m.get("gated") is not False or (m.get("cardData") or {}).get("license")!="apache-2.0":raise ValueError("Source terms changed")
    base="https://huggingface.co/"+MODEL+"/resolve/"+REV+"/"
    idx=get(base+"model.safetensors.index.json",cap=32*1024*1024)
    names=sorted(set(json.loads(idx)["weight_map"].values()))
    files={s["rfilename"]:s for s in m["siblings"]}
    records=[]
    for name in names:
        if not re.fullmatch(r"model-\d+-of-\d+\.safetensors",name):raise ValueError("Unexpected shard path")
        s=files[name];size=s.get("size");sha=(s.get("lfs") or {}).get("sha256")
        if type(size) is not int or size<=0 or not re.fullmatch(r"[a-f0-9]{64}",str(sha)):raise ValueError("Missing publisher checksum")
        records.append({"file":name,"bytes":size,"sha256":sha})
    total=sum(s["bytes"] for s in records)
    if len(records)!=15 or total!=65248893184 or total>MAX_WEIGHTS:raise ValueError("Publisher payload drift")
    cfg=get(base+"config.json")
    c=json.loads(cfg)
    if c.get("model_type")!="gpt_oss" or (c.get("quantization_config") or {}).get("quant_method")!="mxfp4":raise ValueError("Unexpected runtime config")
    return {"status":"PINNED_ACQUISITION_PLAN","repo":MODEL,"revision":REV,"format":"native MXFP4",
            "weights":records,"total_weight_bytes":total,"index_sha256":hashlib.sha256(idx).hexdigest(),"config_sha256":hashlib.sha256(cfg).hexdigest(),
            "min_gpu_vram_bytes":MIN_VRAM,"min_scratch_bytes":2*total+10_000_000_000,"measured_gpu_weight_headroom_bytes":101975851008-total,
            "acquisition_performed":False,"gpu_run_submitted":False,"training_performed":False,
            "required_checks":["registered fixed execution plan","active inventory empty","scratch and shared volume quota","MXFP4 native kernel support","no silent BF16 dequantization","pinned publisher checksum on every shard","bounded context and generation","actual GPU forward then measured LoRA backward feasibility"],
            "policy":"Cloud-only checkpoint acquisition, no fallback to full dequantization, no arbitrary remote code, preserve other candidates."}
if __name__=="__main__":print(json.dumps(build_plan(),indent=2))
