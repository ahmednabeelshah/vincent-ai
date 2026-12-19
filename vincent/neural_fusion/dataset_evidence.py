"""Pinned source-level provenance/terms extraction for retained datasets.
No automatic admission or data download. Evidence lines require human or
independent review; dataset license alone does not establish upstream rights.
"""
import json,hashlib,re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
from .source_review import get
from .frontier_datasets import candidates

ROOT=Path(__file__).parent
RECEIPT=ROOT/"resolved_source_review_receipt_2026-12-13.json"
def review(row,old):
    repo=row["repo"];rev=old.get("revision")
    result={"repo":repo,"revision":rev,"phases":[1,2],"retained":True,"triage":old.get("triage"),"training_approved":False}
    if not rev:return dict(result,status="NO_PINNED_ACCESS")
    try:
        raw=get("https://huggingface.co/datasets/"+quote(repo,safe="/")+"/resolve/"+rev+"/README.md",cap=2*1024*1024)
        s=raw.decode("utf-8")
        patterns={"provenance":r"upstream|source dataset|derived from|generated (by|with|using)|teacher|base dataset|data source","rights":r"license|terms of use|commercial|redistribut|attribution|copyright","split_risk":r"test set|validation|benchmark|decontamin|evaluation|held.out"}
        lines=s.splitlines()
        result.update(status="PINNED_CARD_EVIDENCE",card_sha256=hashlib.sha256(raw).hexdigest(),matches={k:[{"line":i+1,"text":line[:500]} for i,line in enumerate(lines) if re.search(p,line,re.I)][:25] for k,p in patterns.items()})
    except Exception as e:result.update(status="CARD_UNAVAILABLE",error=type(e).__name__)
    return result
def run():
    by={x["repo"]:x for x in json.loads(RECEIPT.read_text())["cards"]}
    with ThreadPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(lambda r:review(r,by.get(r["repo"],{})),candidates()))
    return {"status":"UPSTREAM_EVIDENCE_PREPARATION","sources":rows,"admitted":0,"weights_or_dataset_payload_downloaded":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
