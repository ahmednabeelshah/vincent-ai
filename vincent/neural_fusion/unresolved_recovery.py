"""Targeted recovery of unresolved candidates; no access bypass or full downloads."""
import json,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from urllib.error import HTTPError
from .phase1_preflight import metadata
from .source_review import get
from .all_candidate_audit import read_one,select
ROOT=Path(__file__).parent
def probe(row):
    repo,rev=row["repo"],row["revision"]
    out={"repo":repo,"revision":rev,"retained":True,"status":"UNRESOLVED","training_approved":False,"errors":[]}
    try:
        m=metadata(repo,revision=rev)
        out.update(gated=m.get("gated"),private=m.get("private"),license_declared=(m.get("cardData") or {}).get("license"))
        if m.get("gated") is not False or m.get("private") is not False:
            out.update(status="ACCESS_RESTRICTED",access_page="https://huggingface.co/"+repo);return out
        files={x["rfilename"]:x for x in m["siblings"]}
        def url(n):return "https://huggingface.co/"+repo+"/resolve/"+rev+"/"+quote(n,safe="/")
        idxnames=sorted(n for n in files if n.endswith(".safetensors.index.json"))
        out["index_files"]=idxnames
        st=sorted(n for n in files if n.endswith(".safetensors") and type(files[n].get("size")) is int)
        out["sized_safetensors"]=len(st);out["index_diagnostics"]=[]
        for name in idxnames[:5]:
            try:
                # Larger index only, no checkpoint download.
                raw=get(url(name),cap=128*1024*1024)
                doc=json.loads(raw);idx=doc.get("weight_map")
                if not isinstance(idx,dict) or not idx:raise ValueError("Missing weight map")
                parent=name.rpartition("/")[0]
                mapped={k:(v if v in files else parent+"/"+v) for k,v in idx.items() if isinstance(v,str)}
                missing=sorted(set(mapped.values())-files.keys())
                unsized=[n for n in set(mapped.values()) if n in files and type(files[n].get("size")) is not int]
                out["index_diagnostics"].append({"file":name,"index_bytes":len(raw),"keys":len(idx),"mapped_keys":len(mapped),"missing_shards":len(missing),"unsized_shards":len(unsized),"missing_examples":missing[:3]})
                if missing or unsized or len(mapped)!=len(idx):continue
                out.update(index=name,indexed_tensors=len(mapped),index_reconciled=True,probes=[])
                for kind,key in select(mapped):
                    try:out["probes"].append(read_one(url,files,mapped[key],key,kind))
                    except Exception as e:out["errors"].append(type(e).__name__+":"+str(e)[:120])
                if not out["probes"]:
                    out["probes"].append(read_one(url,files,sorted(set(mapped.values()))[0]))
                out["status"]="BOUNDED_PAYLOAD_VERIFIED" if any(x["payload_read"] for x in out["probes"]) else "INDEX_RECONCILED"
                return out
            except Exception as e:out["index_diagnostics"].append({"file":name,"error":type(e).__name__,"detail":str(e)[:180]})
        # Recover physical evidence independently of a broken publisher index.
        out["probes"]=[]
        if st:
            for shard in dict.fromkeys((st[0],st[len(st)//2])):
                try:out["probes"].append(read_one(url,files,shard))
                except Exception as e:out["errors"].append(type(e).__name__+":"+str(e)[:120])
        out["status"]="PAYLOAD_VERIFIED_INDEX_UNRESOLVED" if any(x["payload_read"] for x in out["probes"]) else "METADATA_ONLY"
    except Exception as e:out["errors"].append(type(e).__name__+":"+str(e)[:180])
    return out
def run():
    p=json.loads((ROOT/"all_candidate_audit_receipt_2026-12-13.json").read_text())
    from .fusion_architecture import blueprint
    active=blueprint()
    repos={x['repo'] for x in active['models']}
    previous=json.loads((ROOT/'unresolved_recovery_receipt_2026-12-13.json').read_text())['sources']
    resolved={x['repo'] for x in previous if x['status']=='BOUNDED_PAYLOAD_VERIFIED'}
    pending=[x for x in p['models'] if x['repo'] in repos-resolved and x['status'] in ('METADATA_ONLY','ACCESS_RESTRICTED')]
    with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(probe,pending))
    return {"status":"TARGETED_RECOVERY","sources":rows,"models_retained":len(active['models']),"datasets_retained":len(active['datasets']),"training_performed":False,"weights_fused":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
