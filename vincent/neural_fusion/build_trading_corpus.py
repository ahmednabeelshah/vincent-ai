"""Build an immutable reference-only SFT corpus; external sources remain tracked, not silently admitted."""
import argparse,hashlib,json,os,tempfile,unicodedata
from pathlib import Path
from .unified_trading import reference_rows
from .frontier_datasets import candidates

def normalized(s):
    return " ".join(unicodedata.normalize("NFKC",s).split())
def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()
def build(root,output):
    output=Path(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    if output.exists(): raise FileExistsError(output)
    rows=list(reference_rows(root))
    groups={}
    for row in rows:
        key=digest(normalized(row["prompt"]))
        groups.setdefault(key,[]).append(row)
    counts={};duplicates=conflicts=0
    h=hashlib.sha256()
    with tempfile.NamedTemporaryFile(dir=output.parent,delete=False) as f:
        temp=Path(f.name)
        try:
            for key,items in sorted(groups.items()):
                if len({normalized(r["completion"]) for r in items})!=1:
                    conflicts+=len(items);continue
                row=items[0]
                duplicates+=len(items)-1
                record={"id":key,"messages":[{"role":"user","content":row["prompt"]},{"role":"assistant","content":row["completion"]}],"provenance":{k:v for k,v in row.items() if k not in ("prompt","completion")}}
                raw=(json.dumps(record,ensure_ascii=False,sort_keys=True)+"\n").encode()
                f.write(raw);h.update(raw)
                kind=row["source_kind"];counts[kind]=counts.get(kind,0)+1
            f.flush();os.fsync(f.fileno())
        except BaseException:
            temp.unlink(missing_ok=True);raise
    os.replace(temp,output)
    return {"status":"REFERENCE_ONLY_CORPUS_BUILT","input_rows":len(rows),"output_rows":sum(counts.values()),"duplicate_rows_removed":duplicates,"conflicting_rows_quarantined":conflicts,"counts":counts,"sha256":h.hexdigest(),"bytes":output.stat().st_size,"external_candidates_retained":len(candidates()),"external_rows_admitted":0,"training_performed":False,"limitation":"Exact normalized prompt deduplication only; independent cross-corpus semantic contamination check required before training."}
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    a=p.parse_args()
    print(json.dumps(build(a.root,a.output),indent=2))
