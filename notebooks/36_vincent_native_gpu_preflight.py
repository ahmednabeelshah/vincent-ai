# Databricks notebook source
"""Vincent-native GPU preflight only; no model downloads or training."""
import hashlib, importlib.metadata, json, os, shutil, tempfile
from pathlib import Path

ROOT = Path("/Volumes/workspace/default/vincent_checkpoints")
INPUTS = ROOT / "native_unification_inputs"
FILES = {
    "expert-chunks.json": "c93c282cbfc62ca9efea2b2173c45c8b1fb5b6b8336a516e5b99208edf94f646",
    "corpus/reference-structured-clean.jsonl": "de12fa2bb561a5d7d753b5167fe18cbaac0ce2ebd53b90fd96dbf40376245a3c",
}
def checked_hash(path, expected, limit=256*1024*1024):
    if not path.is_file() or path.is_symlink() or not 0<path.stat().st_size<=limit: return False
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()==expected

def run():
    import torch
    result={"status":"GPU_PREFLIGHT_MEASURED","source_backbone":None,"training_performed":False,"weight_download_performed":False,"remote_quota_verified":False,"compute_budget_verified":False,"native_fp8_mxfp4_verified":False,"cuda_available":torch.cuda.is_available(),"device_count":torch.cuda.device_count(),"gpu_probe":False,"volume_rw":False,"inputs_verified":{}}
    if result["device_count"]==1:
        p=torch.cuda.get_device_properties(0)
        result.update(gpu_name=p.name,vram_bytes=p.total_memory,free_vram_bytes=torch.cuda.mem_get_info()[0],bf16_supported=torch.cuda.is_bf16_supported(),torch_version=torch.__version__,cuda_version=torch.version.cuda)
        # Actual bounded CUDA forward/backward, not a full model or native low-bit kernel test.
        x=torch.arange(256,device="cuda",dtype=torch.float32).reshape(16,16).requires_grad_(True)
        y=(x @ torch.eye(16,device="cuda")).sum()
        y.backward();torch.cuda.synchronize()
        result["gpu_probe"]=bool(torch.equal(x.grad,torch.ones_like(x)))
        del x,y
    if ROOT.is_dir() and not ROOT.is_symlink():
        payload=b"Vincent native GPU bounded preflight v1\n"*4096
        temp=None
        try:
            with tempfile.NamedTemporaryFile(dir=ROOT,prefix=".vincent-native-gpu-preflight-",delete=False) as f:
                temp=Path(f.name);f.write(payload);f.flush();os.fsync(f.fileno())
            result["volume_rw"]=temp.read_bytes()==payload
            result["volume_probe_bytes"]=len(payload)
            result["mount_reported_free_bytes"]=shutil.disk_usage(ROOT).free
        finally:
            if temp is not None:temp.unlink(missing_ok=True)
    for rel,digest in FILES.items():
        result["inputs_verified"][rel]=checked_hash(INPUTS/rel,digest)
    result["terms_admission_verified"]=False
    result["training_ready"]=False
    return result
if __name__=="__main__":
    if "dbutils" not in globals():
        raise RuntimeError("Run only as registered Databricks GPU preflight")
    report=run()
    if "spark" in globals():
        principal=spark.sql("SELECT current_user() AS runner").first()["runner"]
        report["effective_runner_sha256"]=hashlib.sha256(principal.encode()).hexdigest()
    dbutils.notebook.exit(json.dumps(report,allow_nan=False))
