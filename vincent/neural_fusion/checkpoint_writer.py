"""Transactional bounded safetensors checkpoint tensor writer.

Only for independently reviewed same-lineage dense checkpoints. Does not select
a backbone, convert quantization, infer contributor rights, or build a runnable
heterogeneous network. The caller must supply verified evidence and file hashes.
"""
import hashlib,json,os,re,shutil,tempfile,math
from pathlib import Path
from contextlib import ExitStack
from .fusion_architecture import merge_gate
from .fusion_optimization import fused_slot
HEX=re.compile(r"[a-f0-9]{64}")
NAME=re.compile(r"[A-Za-z0-9_.-]+\.safetensors")
def file_sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for c in iter(lambda:f.read(8*1024*1024),b""):h.update(c)
    return h.hexdigest()
def open_verified(root,manifest):
    from safetensors import safe_open
    root=Path(root)
    if root.is_symlink() or not root.is_dir():raise ValueError("Invalid source directory")
    path=root/"model.safetensors.index.json"
    if path.is_symlink() or not path.is_file() or file_sha(path)!=manifest["index_sha256"]:raise ValueError("Index identity")
    idx=json.loads(path.read_text())["weight_map"]
    if not idx or set(idx.values())!=set(manifest["shards"]):raise ValueError("Manifest coverage")
    actual={}
    for name,digest in manifest["shards"].items():
        if not NAME.fullmatch(name) or not HEX.fullmatch(digest):raise ValueError("Unsafe shard manifest")
        f=root/name
        if f.is_symlink() or not f.is_file() or file_sha(f)!=digest:raise ValueError("Shard identity")
        with safe_open(str(f),framework="pt",device="cpu") as handle:
            for k in handle.keys():
                if k in actual:raise ValueError("Duplicate tensor")
                actual[k]=name
    if actual!=idx:raise ValueError("Index/header mismatch")
    return root,idx
def write_checkpoint(sources,output,coefficients,evidence,*,max_tensor_bytes=128*1024*1024,max_shard_bytes=512*1024*1024):
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    if merge_gate(evidence)!="VERIFIED_MERGE_CANDIDATE":raise ValueError("Independent evidence incomplete")
    sources=list(sources);coefficients=list(coefficients)
    if [s["revision"] for s in sources]!=evidence["revisions"] or len(coefficients)!=len(sources):raise ValueError("Source identity mismatch")
    if any(not math.isfinite(x) or x<=0 for x in coefficients):raise ValueError("Invalid coefficient")
    if not 0<max_tensor_bytes<=max_shard_bytes:raise ValueError("Invalid size caps")
    if any(s.get("representation")!="dense_unquantized" for s in sources):raise ValueError("Only verified unquantized inputs")
    loaded=[open_verified(s["path"],s) for s in sources]
    keys=sorted(loaded[0][1])
    if any(set(idx)!=set(keys) for _,idx in loaded):raise ValueError("Tensor slot mismatch")
    output=Path(output)
    if output.exists() or output.is_symlink():raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    temp=Path(tempfile.mkdtemp(prefix=".fusion-",dir=output.parent))
    # Exclusive output directory reservation prevents concurrent publication.
    reserved=False
    dtype_bytes={"F64":8,"F32":4,"F16":2,"BF16":2}
    index={};shards={};buf={};size=0;total=0;duplicates=0
    def flush():
        nonlocal buf,size
        if not buf:return
        name=f"model-{len(shards)+1:06d}.safetensors"
        f=temp/name;save_file(buf,str(f),metadata={"format":"pt"})
        with f.open("rb") as h:os.fsync(h.fileno())
        shards[name]=file_sha(f)
        for k in buf:index[k]=name
        buf={};size=0
    try:
        for key in keys:
            if re.search(r"weight_packed|weight_scale|zero_point|quant_state|qweight|qzeros",key,re.I):raise ValueError("Quantized slot unsupported")
            with ExitStack() as stack:
                handles=[stack.enter_context(safe_open(str(root/idx[key]),framework="pt",device="cpu")) for root,idx in loaded]
                views=[h.get_slice(key) for h in handles]
                shape=views[0].get_shape();dtype=views[0].get_dtype()
                if dtype not in dtype_bytes or any(v.get_shape()!=shape or v.get_dtype()!=dtype for v in views):raise ValueError("Incompatible dense slot")
                n=math.prod(shape)*dtype_bytes[dtype]
                if not 0<n<=max_tensor_bytes:raise ValueError("Tensor exceeds bounded staging limit")
                tensors=[h.get_tensor(key) for h in handles]
                result,receipt=fused_slot(tensors,coefficients,key,evidence=evidence)
            if size+n>max_shard_bytes:flush()
            buf[key]=result.contiguous();size+=n;total+=n;duplicates+=receipt["duplicates"]
        flush()
        idx={"metadata":{"total_size":total},"weight_map":index}
        (temp/"model.safetensors.index.json").write_text(json.dumps(idx,sort_keys=True))
        report={"status":"DENSE_TENSOR_CHECKPOINT_WRITTEN","source_revisions":evidence["revisions"],"source_manifests":[{"revision":s["revision"],"index_sha256":s["index_sha256"],"shards":s["shards"]} for s in sources],"coefficients":coefficients,"tensor_count":len(index),"payload_bytes":total,"exact_duplicate_inputs":duplicates,"shard_sha256":shards,"index_sha256":file_sha(temp/"model.safetensors.index.json"),"standalone_runtime_verified":False,"training_performed":False}
        (temp/"fusion_receipt.json").write_text(json.dumps(report,sort_keys=True))
        # Publish only after output hashes and index coverage are checked.
        open_verified(temp,{"index_sha256":report["index_sha256"],"shards":shards})
        output.mkdir();reserved=True
        # Directory exists as an empty exclusive reservation; rename replaces it atomically.
        os.replace(temp,output);reserved=False
        return report
    finally:
        if temp.exists():shutil.rmtree(temp)
        if reserved:output.rmdir()
