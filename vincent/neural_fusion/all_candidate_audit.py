"""All-candidate bounded native checkpoint inventory and tensor evidence.
One record per registered model, all active pair routes, no full checkpoints.
Prior immutable results are reused; new bounded reads are explicitly partial.
"""
import json,re,hashlib,struct
from pathlib import Path
from itertools import combinations
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from .fusion_architecture import blueprint
from .phase1_preflight import metadata,BoundedRange
from .source_review import get
from .compatibility_probe import parse_header,HEADER_CAP
from .fusion_optimization import canonical

ROOT=Path(__file__).parent
MAX_PAYLOAD=8*1024*1024
def sha(b):return hashlib.sha256(b).hexdigest()
def idx_load(files,url):
    candidates=sorted((n for n in files if n.endswith(".safetensors.index.json")),key=lambda n:(n!="model.safetensors.index.json",n.count("/"),n))
    for n in candidates[:5]:
        try:
            doc=json.loads(get(url(n),cap=32*1024*1024))
            idx=doc["weight_map"]
            parent=n.rpartition("/")[0]
            idx={k:(v if v in files else parent+"/"+v) for k,v in idx.items()}
            if idx and set(idx.values())<=files.keys() and all(type(files[v].get("size")) is int for v in set(idx.values())):return n,idx
        except Exception:continue
    return None,{}

def select(idx):
    router=sorted(k for k in idx if re.search(r"(?:\.mlp|\.block_sparse_moe|\.feed_forward|\.mixer|\.moe)\.(?:gate|router)\.weight$",k))
    norms=sorted(k for k in idx if re.search(r"(?:norm|layernorm)\.weight$",k))
    out=[]
    if router:out.append(("router",router[len(router)//2]))
    if norms:out.append(("normalization",norms[len(norms)//2]))
    return out

def read_one(url,files,shard,key=None,kind=None):
    size=files[shard]["size"]
    r=BoundedRange(url(shard),size,cap=8+HEADER_CAP+MAX_PAYLOAD)
    n=struct.unpack("<Q",r.read(8))[0]
    if not 0<n<=HEADER_CAP or n+8>size:raise ValueError("Header bound")
    h=r.read(n);entries=parse_header(h,size)
    if key is None:
        candidates=select(entries)
        if candidates:kind,key=candidates[0]
        else:
            key=next((k for k,v in entries.items() if 0<v["data_offsets"][1]-v["data_offsets"][0]<=MAX_PAYLOAD),None)
            kind="native_bounded_tensor"
    out={"shard":shard,"header_sha256":sha(h),"tensor_count":len(entries),"header_bytes":8+n,"kind":kind,"slot":key,"payload_read":False}
    if key is not None:
        v=entries[key];a,b=v["data_offsets"]
        out.update(dtype=v["dtype"],shape=v["shape"],bytes=b-a)
        if 0<b-a<=MAX_PAYLOAD:
            r.seek(8+n+a);raw=r.read(b-a)
            out.update(payload_read=True,payload_sha256=sha(raw))
    return out

def probe(row,prior):
    repo,rev=row["repo"],row["revision"]
    out={"repo":repo,"revision":rev,"status":"UNRESOLVED","training_approved":False,"full_checkpoint_read":False,"native_inference_verified":False}
    if not rev:return dict(out,status="UNPINNED")
    try:
        m=metadata(repo,revision=rev)
        out.update(license_declared=(m.get("cardData") or {}).get("license"),gated=m.get("gated"),private=m.get("private"))
        if m.get("gated") is not False or m.get("private") is not False:return dict(out,status="ACCESS_RESTRICTED")
        files={x["rfilename"]:x for x in m["siblings"]}
        def url(n):return "https://huggingface.co/"+repo+"/resolve/"+rev+"/"+quote(n,safe="/")
        out["terms_files"]=[n for n in files if n in ("README.md","LICENSE","LICENSE.md","LICENSE.txt","NOTICE")]
        out["config_files"]=[n for n in files if n in ("config.json","params.json") or n.endswith("/config.json")][:10]
        if out["config_files"]:
            cfg=out["config_files"][0]
            raw=get(url(cfg),cap=2*1024*1024);out["config_sha256"]=sha(raw)
        if prior and prior["revision"]==rev:
            out.update(status="REUSED_REAL_ROUTER_AND_EXPERT_EVIDENCE",prior_router=prior["slot"],prior_router_shape=prior["shape"],prior_router_payload_sha256=prior["payload_sha256"])
            return out
        name,idx=idx_load(files,url)
        out["index"]=name;out["indexed_tensors"]=len(idx);out["probes"]=[];out["errors"]=[]
        if idx:
            keys=select(idx);out["index_shards"]=len(set(idx.values()))
            for kind,key in keys:
                try:out["probes"].append(read_one(url,files,idx[key],key,kind))
                except Exception as e:out["errors"].append({"slot":key,"error":type(e).__name__+":"+str(e)[:100]})
            if not keys:
                try:out["probes"].append(read_one(url,files,sorted(set(idx.values()))[0]))
                except Exception as e:out["errors"].append({"error":type(e).__name__})
        else:
            # Native storage only: never combine alternative quantization formats.
            native=sorted(n for n,f in files.items() if re.fullmatch(r"consolidated-\d+-of-\d+\.safetensors",n) and type(f.get("size")) is int)
            if native:
                out["native_shards"]=len(native)
                try:out["probes"].append(read_one(url,files,native[len(native)//2]))
                except Exception as e:out["errors"].append({"error":type(e).__name__+":"+str(e)[:100]})
            else:out["candidate_index_files"]=[n for n in files if n.endswith(".index.json")][:12]
        out["status"]="BOUNDED_PAYLOAD_VERIFIED" if any(x["payload_read"] for x in out["probes"]) else "HEADER_ONLY" if out["probes"] else "METADATA_ONLY"
    except Exception as e:out.update(error=type(e).__name__,detail=str(e)[:140])
    return out

def run():
    p=blueprint()
    old=json.loads((ROOT/"router_correspondence_receipt_2026-12-13.json").read_text())
    prior={x["repo"]:x for x in old["sources"]}
    with ThreadPoolExecutor(max_workers=8) as pool:rows=list(pool.map(lambda r:probe(r,prior.get(r["repo"])),p["models"]))
    by={r["repo"]:r for r in rows}
    pairs=[]
    for pair in p["pair_screen"]:
        a,b=pair["sources"];x,y=by[a],by[b]
        pairs.append({**pair,"candidate_status":[x["status"],y["status"]],"full_semantic_alignment_verified":False})
    assert len(rows)==len(p["models"]) and len(pairs)==len(rows)*(len(rows)-1)//2
    return {"status":"ALL_CANDIDATE_COVERAGE","models":rows,"pairs":pairs,"models_retained":len(rows),"datasets_retained":len(p["datasets"]),"training_performed":False,"weights_fused":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
