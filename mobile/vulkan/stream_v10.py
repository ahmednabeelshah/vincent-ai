"""Private V10 streaming pilot via the owner's existing Databricks SDK authentication.
No checkpoint files written locally; all weights transferred once into host RAM.
"""
import argparse
import contextlib
import hashlib
import json
import math
import struct
import sys
import time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from private_checkpoint import unique, DTYPES, V10_MANIFEST, V10_BYTES
from vk_backend import Vulkan

ROOT="dbfs:/Volumes/workspace/default/vincent_checkpoints/native_sampled_functional_fusion_v10_bounded_v2/candidates/b1429e3187ba463e8fe1f7275258ea93"
META_CAP=8*1024**2
TENSOR_CAP=256*1024**2
CHUNK_BYTES=1024**2
MIB=1024**2

def available_bytes():
    return int(next(l.split()[1] for l in Path('/proc/meminfo').read_text().splitlines() if l.startswith('MemAvailable:')))*1024

def scratch_budget(config):
    # Conservative FP32 dequantization bound: one branch's retained matrices
    # plus a temporary for its largest conversion. Include runtime/GPU headroom.
    maximum=0
    specs=[p for layer in config['layer_peer_specs'] for p in layer]
    specs.extend(p for group in config.get('peer_expansion',{}).values() for p in group)
    for p in specs:
        i=int(p['in_dim']);o=int(p['out_dim']);h=int(p.get('mid_dim',o))
        kind=p['kind']
        if kind in ('swiglu_expert','clamped_swiglu_expert','kimi_situ_expert'):
            sizes=[i*h,i*h,h*o]
        elif kind=='mamba2_ssm_block':sizes=[2*h*i,h*o]
        elif kind=='mla_latent_block':sizes=[i*h,h*o]
        elif kind=='norm_spectral':sizes=[i]
        else:sizes=[i*o]
        if config.get('use_int8_peer_weights',True):
            maximum=max(maximum,4*(sum(sizes)+max(sizes)))
    return maximum+512*MIB


def safe_name(name):
    if not isinstance(name,str) or Path(name).name!=name or name in ("",".","..") or "\\" in name:
        raise ValueError("Invalid member name")
    return name

@contextlib.contextmanager
def remote_sdk(client,name):
    response=client.files.download(ROOT.removeprefix("dbfs:")+"/"+safe_name(name))
    stream=response.contents
    if stream is None:raise RuntimeError("Missing Databricks response stream")
    try:
        yield stream
    finally:
        stream.close()

def metadata(open_member,name,expected=None):
    with open_member(name) as f:
        data=f.read(META_CAP+1)
        if len(data)>META_CAP:raise ValueError("Metadata size cap")
    if expected and hashlib.sha256(data).hexdigest()!=expected:
        raise ValueError("Metadata checksum mismatch: "+name)
    return data

def parse(data):
    return json.loads(data,object_pairs_hook=unique)

def inspect(open_member,expected=V10_MANIFEST,expected_bytes=V10_BYTES):
    mraw=metadata(open_member,"provenance_manifest.json",expected)
    m=parse(mraw)
    marker=parse(metadata(open_member,"VINCent_COMPLETE.json"))
    files={**m["shard_sha256"],"config.json":m["config_sha256"],
           "model.safetensors.index.json":m["index_sha256"],"tokenizer.json":m["tokenizer_file_sha256"],
           "provenance_manifest.json":expected}
    if (m["schema"]!="vincent-native-heterogeneous-lm-v1" or m["source_backbone"] is not None
        or marker.get("manifest_sha256")!=expected or marker.get("files")!=files
        or marker.get("status")!="PRIVATE_CHECKPOINT_READBACK_VERIFIED"
        or marker.get("public_distribution") is not False or marker.get("bytes")!=expected_bytes):
        raise ValueError("Checkpoint identity mismatch")
    for name,digest in files.items():
        safe_name(name)
        if len(bytes.fromhex(digest))!=32:raise ValueError("Invalid digest")
    cfg=metadata(open_member,"config.json",files["config.json"])
    idx=metadata(open_member,"model.safetensors.index.json",files["model.safetensors.index.json"])
    tok=metadata(open_member,"tokenizer.json",files["tokenizer.json"])
    config=parse(cfg);index=parse(idx)["weight_map"]
    peers=[p["repo"] for layer in config["layer_peer_specs"] for p in layer]
    blocks=sum(map(len,config.get("peer_expansion",{}).values()))
    if peers!=m["peer_ids"] or len(peers)!=m["peer_count"] or len(index)!=m["tensor_count"] or set(index.values())!=set(m["shard_sha256"]):
        raise ValueError("Checkpoint inventory mismatch")
    if expected==V10_MANIFEST and (len(peers)!=27 or blocks!=56):
        raise ValueError("V10 scope mismatch")
    return m,config,index,len(mraw)+len(cfg)+len(idx)+len(tok)

def restore_stream(open_member,expected=V10_MANIFEST,expected_bytes=V10_BYTES,*,checked=None):
    import torch
    from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM
    from vincent.neural_fusion.expanded_fusion import install_blocks
    from vincent.fusion_research.quant_adapters import unified_branch_factory
    from vincent.neural_fusion.kimi_situ_expansion import branch_factory
    m,config,index,total=inspect(open_member,expected,expected_bytes) if checked is None else checked
    specs=config.pop("peer_expansion")
    factory=unified_branch_factory if any(s["kind"] in ("clamped_swiglu_expert","mamba2_ssm_block","mla_latent_block") for ss in specs.values() for s in ss) else branch_factory
    model=install_blocks(VincentNativeLM(config),specs,factory,copy_parent=False)
    target=model.state_dict()
    if set(target)!=set(index):raise ValueError("Model/index mismatch")
    seen=set()
    with torch.no_grad():
        for name,digest in m["shard_sha256"].items():
            h=hashlib.sha256()
            def read_exact(f,n):
                nonlocal total
                if n<0 or n> TENSOR_CAP or total+n>expected_bytes:raise ValueError("Stream size cap")
                raw=bytearray(n);view=memoryview(raw);offset=0
                while offset<n:
                    chunk=f.read(min(1024**2,n-offset))
                    if not chunk:raise ValueError("Truncated stream")
                    view[offset:offset+len(chunk)]=chunk
                    offset+=len(chunk)
                total+=n;h.update(raw)
                return raw
            with open_member(name) as f:
                n=struct.unpack("<Q",read_exact(f,8))[0]
                if not 2<=n<=META_CAP:raise ValueError("Invalid shard header")
                entries=parse(read_exact(f,n));entries.pop("__metadata__",None)
                cursor=0
                for k,e in sorted(entries.items(),key=lambda pair:pair[1]["data_offsets"]):
                    a,b=e["data_offsets"];shape=e["shape"];dtype=e["dtype"]
                    if (k not in target or k in seen or index[k]!=name or dtype not in DTYPES
                        or any(type(d) is not int or d<0 for d in shape)
                        or type(a) is not int or type(b) is not int or a!=cursor
                        or b-a!=math.prod(shape)*DTYPES[dtype][1]
                        or tuple(shape)!=tuple(target[k].shape) or getattr(torch,DTYPES[dtype][0])!=target[k].dtype):
                        raise ValueError("Shard tensor schema mismatch")
                    if b-a>TENSOR_CAP:raise ValueError("Tensor size cap")
                    dst=target[k]
                    if not dst.is_contiguous():raise ValueError("Noncontiguous checkpoint destination")
                    flat=dst.view(-1);itemsize=dst.element_size()
                    for offset in range(0,b-a,CHUNK_BYTES):
                        raw=read_exact(f,min(CHUNK_BYTES,b-a-offset))
                        t=torch.frombuffer(raw,dtype=dst.dtype)
                        flat.narrow(0,offset//itemsize,t.numel()).copy_(t)
                        del t,raw
                    cursor=b;seen.add(k)
                if f.read(1):raise ValueError("Unexpected trailing shard bytes")
            if h.hexdigest()!=digest:raise ValueError("Shard SHA256 mismatch: "+name)
            print("Verified shard:",name,flush=True)
    if seen!=set(target) or total!=expected_bytes:raise ValueError("Incomplete checkpoint")
    return model.eval()

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--profile",help="Existing Databricks SDK configuration profile")
    p.add_argument("--build",type=Path,default=Path.home()/".cache/vincent-vulkan")
    p.add_argument("--probe",action="store_true",help="Metadata only; no weight transfer")
    args=p.parse_args()
    from databricks.sdk import WorkspaceClient
    client=WorkspaceClient(**({'profile':args.profile} if args.profile else {}))
    open_member=lambda name:remote_sdk(client,name)
    checked=inspect(open_member)
    print("Exact V10 metadata verified; 27 peers / 56 blocks",flush=True)
    if args.probe:
        print("STREAM_PROBE_PASS (metadata only)");return
    import torch
    from model_bridge import VincentVulkanMode
    torch.set_num_threads(2)
    scratch=scratch_budget(checked[1])
    required=V10_BYTES+scratch
    avail=available_bytes()
    print(f"RAM after runtime import: {avail//MIB} MiB; estimated required: {(required+MIB-1)//MIB} MiB",flush=True)
    if avail<required:
        raise RuntimeError("Insufficient RAM for the original weights and estimated inference scratch")
    with Vulkan(args.build) as vk:
        start=time.monotonic()
        model=restore_stream(open_member,checked=checked)
        load_seconds=time.monotonic()-start
        print(f'Checkpoint fully verified; remaining RAM: {available_bytes()//MIB} MiB',flush=True)
        if available_bytes()<scratch:raise RuntimeError('Insufficient inference headroom after verified load')
        cases=[]
        with torch.inference_mode():
            for ids in ([1,2],[1,2,3,4]):
                x=torch.tensor([ids],dtype=torch.long)
                t=time.monotonic();ref=model(x)["logits"];cpu=time.monotonic()-t
                t=time.monotonic()
                with VincentVulkanMode(vk) as mode:out=model(x)["logits"]
                gpu=time.monotonic()-t
                torch.testing.assert_close(out,ref,rtol=5e-4,atol=1e-4)
                assert torch.equal(out.argmax(-1),ref.argmax(-1))
                assert mode.linear_calls and mode.attention_calls
                cases.append(dict(tokens=len(ids),cpu_seconds=cpu,hybrid_seconds=gpu,
                                  max_abs_error=float((out-ref).abs().max())))
        print(json.dumps(dict(status="V10_STREAMED_SHORT_FORWARD_PARITY",hardware=vk.device_type in (1,2),
            device=vk.device,manifest=V10_MANIFEST,verified_bytes=V10_BYTES,
            checkpoint_files_written=0,load_seconds=load_seconds,dispatches=vk.dispatches,cases=cases,
            full_evaluation_complete=False,quality_acceptance=False),indent=2))
if __name__=="__main__":main()
