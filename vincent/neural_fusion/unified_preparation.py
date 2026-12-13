"""Unified checkpoint preparation: full schema manifests, source evidence, no individual runs."""
import hashlib,json,re,struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from .phase1_preflight import metadata,BoundedRange
from .source_review import get
from .compatibility_probe import parse_header,HEADER_CAP
from .fusion_optimization import canonical
from .fusion_architecture import blueprint

ROOT=Path(__file__).parent
HEX=re.compile(r"[a-f0-9]{64}")
# Focus expanded header acquisition on structurally promising families, not hardware fit.
FAMILIES=(("zai-org/GLM-4.6","zai-org/GLM-4.7"),("MiniMaxAI/MiniMax-M2","MiniMaxAI/MiniMax-M2.1","MiniMaxAI/MiniMax-M2.5"))
def sha(raw):return hashlib.sha256(raw).hexdigest()

def inventory(row):
    repo,rev=row["repo"],row["revision"]
    m=metadata(repo,revision=rev)
    if m.get("gated") is not False or m.get("private") is not False:raise ValueError("Restricted source")
    files={f["rfilename"]:f for f in m["siblings"]}
    prefix="https://huggingface.co/"+repo+"/resolve/"+rev+"/"
    def url(n):return prefix+quote(n,safe="/")
    idx=json.loads(get(url("model.safetensors.index.json"),cap=32*1024*1024))["weight_map"]
    names=sorted(set(idx.values()))
    if not names or not set(names)<=files.keys():raise ValueError("Index mismatch")
    if len(names)>300:raise ValueError("Bounded header count")
    if any(not re.fullmatch(r"[A-Za-z0-9_.-]+\.safetensors",n) for n in names):raise ValueError("Invalid shard name")
    shards=[]
    for n in names:
        f=files[n];h=(f.get("lfs") or {}).get("sha256")
        if type(f.get("size")) is not int or f["size"]<=8:raise ValueError("Invalid shard size")
        shards.append({"name":n,"bytes":f["size"],"publisher_sha256":h if isinstance(h,str) and HEX.fullmatch(h) else None})
    # Pinned publisher terms and lineage evidence, not inferred rights.
    docs={}
    for n in ("README.md","LICENSE","LICENSE.md","LICENSE.txt","NOTICE"):
        if n in files:
            try:
                raw=get(url(n),cap=2*1024*1024)
                s=raw.decode("utf-8")
                docs[n]={"sha256":sha(raw),"bytes":len(raw),"lineage_lines":[line[:500] for line in s.splitlines() if re.search(r"base.model|based on|continued training|fine.tuned from|derived from|pretrained from",line,re.I)][:20],"terms_lines":[line[:500] for line in s.splitlines() if re.search(r"license|commercial|redistribut|derivative|attribution",line,re.I)][:25]}
            except Exception as e:docs[n]={"error":type(e).__name__}
    return {"repo":repo,"revision":rev,"index":idx,"shards":shards,"docs":docs,"license_declared":(m.get("cardData") or {}).get("license"),"url":url}

def read_schema(item,shard):
    name=shard["name"];size=shard["bytes"]
    try:
        r=BoundedRange(item["url"](name),size,cap=8+HEADER_CAP)
        n=struct.unpack("<Q",r.read(8))[0]
        if not 0<n<=HEADER_CAP or n+8>size:raise ValueError("Header length")
        raw=r.read(n);entries=parse_header(raw,size)
        expected={k for k,v in item["index"].items() if v==name}
        if expected!=set(entries):raise ValueError("Index/header mismatch")
        schema={k:{"shape":v["shape"],"dtype":v["dtype"],"bytes":v["data_offsets"][1]-v["data_offsets"][0]} for k,v in entries.items()}
        return {"name":name,"schema":schema,"header_sha256":sha(raw),"range_bytes":r.transferred}
    except Exception as e:return {"name":name,"error":type(e).__name__+":"+str(e)[:120]}

def compare_schema(a,b):
    x=a["schema"];y=b["schema"];common=set(x)&set(y)
    equal=sum(x[k]==y[k] for k in common)
    return {"sources":[a["repo"],b["repo"]],"common_keys":len(common),"matching_schema":equal,"mismatching_schema":len(common)-equal,"only_first":len(set(x)-set(y)),"only_second":len(set(y)-set(x)),"complete":a["complete"] and b["complete"],"weight_identity_verified":False,"merge_approved":False}

def summarize(item,results):
    schema={}
    for r in results:
        for k,v in r.get("schema",{}).items():
            if k in schema:raise ValueError("Duplicate tensor key")
            schema[k]=v
    errors=[{"shard":r["name"],"error":r["error"]} for r in results if "error" in r]
    return {"repo":item["repo"],"revision":item["revision"],"complete":not errors and set(schema)==set(item["index"]),"schema":schema,"schema_sha256":sha(canonical(schema)),"expected_keys":len(item["index"]),"inspected_keys":len(schema),"shards_expected":len(item["shards"]),"shards_read":len(results)-len(errors),"range_bytes":sum(r.get("range_bytes",0) for r in results),"errors":errors,"docs":item["docs"],"license_declared":item["license_declared"],"publisher_shard_digests":[s["publisher_sha256"] for s in item["shards"] if s["publisher_sha256"]]}

def run():
    p=blueprint();wanted={n for family in FAMILIES for n in family};rows=[r for r in p["models"] if r["repo"] in wanted]
    items=[];fail=[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        futures={pool.submit(inventory,r):r for r in rows}
        for f,r in futures.items():
            try:items.append(f.result())
            except Exception as e:fail.append({"repo":r["repo"],"error":type(e).__name__+":"+str(e)[:160]})
    # Bounded global pool; no model execution or full weight transfer.
    groups={i["repo"]:[] for i in items}
    with ThreadPoolExecutor(max_workers=12) as pool:
        futures=[(i["repo"],pool.submit(read_schema,i,s)) for i in items for s in i["shards"]]
        for repo,f in futures:groups[repo].append(f.result())
    out=[summarize(i,groups[i["repo"]]) for i in items];by={r["repo"]:r for r in out}
    from itertools import combinations
    pairs=[compare_schema(by[a],by[b]) for family in FAMILIES for a,b in combinations(family,2) if a in by and b in by]
    for r in out:r.pop("schema")
    return {"status":"UNIFIED_SCHEMA_PREPARATION","models_retained":len(p["models"]),"datasets_retained":len(p["datasets"]),"sources":out,"pairs":pairs,"inventory_errors":fail,"training_performed":False,"full_weights_downloaded":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
