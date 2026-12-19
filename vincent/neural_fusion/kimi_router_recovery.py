"""Follow-up bounded Kimi router comparison using reconciled index evidence."""
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from .phase1_preflight import metadata
from . import router_correspondence as rc

def run():
    rows=json.loads((Path(__file__).parent/"unresolved_recovery_receipt_2026-12-13.json").read_text())["sources"]
    rows=[r for r in rows if r.get("index_reconciled")]
    assert len(rows)==2
    rc.MAX_ROUTER=16*1024*1024
    def probe(row):
        repo,rev=row["repo"],row["revision"]
        m=metadata(repo,revision=rev)
        if m.get("gated") is not False or m.get("private") is not False:raise ValueError("Restricted")
        p=next(x for x in row["probes"] if x["kind"]=="router")
        f=next(x for x in m["siblings"] if x["rfilename"]==p["shard"])
        item={"index":{p["slot"]:p["shard"]},"shards":[{"name":p["shard"],"bytes":f["size"]}],"url":lambda n:"https://huggingface.co/"+repo+"/resolve/"+rev+"/"+quote(n,safe="/")}
        a,meta=rc.read_router(item,p["slot"])
        if meta["shape"]!=p["shape"] or meta["dtype"]!=p["dtype"]:raise ValueError("Schema drift")
        return a,{"repo":repo,"revision":rev,**meta}
    with ThreadPoolExecutor(max_workers=2) as p:results=list(p.map(probe,rows))
    a,b=results
    return {"sources":[a[1],b[1]],"comparison":rc.correspondence(a[0],b[0]),"native_expert_alignment_verified":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
