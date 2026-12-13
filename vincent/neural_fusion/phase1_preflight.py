"""Bounded Phase 1 recovery and CPU preflight. No model weight downloads or GPU submission."""
import hashlib,json,re,io
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import quote,urlencode
from urllib.request import Request,urlopen
from .source_review import get

MODEL="openai/gpt-oss-120b"
REV="b5c939de8f754692c1647ca79fbf85e8c1e70f8a"
DATASET="open-r1/OpenR1-Math-220k"
DATA_REV="e4e141ec9dea9f8326f4d347be56105859b2bd68"

def metadata(repo,kind="models",revision=None):
    url="https://huggingface.co/api/"+kind+"/"+quote(repo,safe="/")
    if revision: url+="/revision/"+revision
    m=json.loads(get(url+"?blobs=true",cap=8*1024*1024))
    if m.get("id")!=repo or not re.fullmatch(r"[a-f0-9]{40}",str(m.get("sha",""))): raise ValueError("Identity mismatch")
    if revision and m["sha"]!=revision: raise ValueError("Revision mismatch")
    return m

def recover_model(repo):
    out={"repo":repo,"access_bypass":False,"training_approved":False}
    try:
        m=metadata(repo); out.update(revision=m["sha"],gated=m.get("gated"),private=m.get("private"),license_declared=(m.get("cardData") or {}).get("license"))
        if m.get("private") is not False or m.get("gated") is not False:
            out["status"]="GATED_METADATA_ONLY";return out
        files={r["rfilename"]:r for r in m.get("siblings",[])}
        out["config_candidates"]=[n for n in files if n in ("config.json","params.json") or n.endswith("/config.json")][:20]
        out["index_candidates"]=[n for n in files if n.endswith(".safetensors.index.json")][:20]
        for cfg in out["config_candidates"]:
            raw=get("https://huggingface.co/"+repo+"/resolve/"+m["sha"]+"/"+quote(cfg,safe="/"))
            config=json.loads(raw)
            out.update(config_file=cfg,config_sha256=hashlib.sha256(raw).hexdigest(),config_keys=sorted(config)[:40])
            break
        # Validate publisher index if available; native consolidated shard enumeration is
        # a storage receipt, not proof of a usable model loader.
        for idx in out["index_candidates"]:
            try:
                data=json.loads(get("https://huggingface.co/"+repo+"/resolve/"+m["sha"]+"/"+quote(idx,safe="/"),cap=32*1024*1024))
                names=set(data["weight_map"].values())
                parent=idx.rpartition("/")[0]
                if parent: names={parent+"/"+n for n in names}
                if not names or not names<=files.keys(): continue
                if not all(type(files[n].get("size")) is int for n in names): continue
                out.update(index=idx,weight_files=len(names),weight_bytes=sum(files[n]["size"] for n in names),status="INDEX_VERIFIED")
                return out
            except (HTTPError,ValueError,KeyError): continue
        native=[n for n in files if re.fullmatch(r"consolidated-\d+-of-\d+\.safetensors",n)]
        if native:
            matches=[re.fullmatch(r"consolidated-(\d+)-of-(\d+)\.safetensors",n) for n in native]
            totals={int(x[2]) for x in matches}
            if len(totals)==1 and {int(x[1]) for x in matches}==set(range(1,next(iter(totals))+1)) and all(type(files[n].get("size")) is int for n in native):
                out.update(weight_files=len(native),weight_bytes=sum(files[n]["size"] for n in native),status="NATIVE_MANIFEST_VERIFIED",runtime_verified=False)
                return out
        out["status"]="PARTIAL_METADATA"
    except HTTPError as e: out.update(status="HTTP_UNAVAILABLE",http_status=e.code)
    except Exception as e: out.update(status="PARTIAL_METADATA",error=type(e).__name__)
    return out

def dataset_recovery():
    repo="RESMP-DEV/Fable-GPT-5.5-Distillation-Traces"
    try:
        m=metadata(repo,"datasets")
        return {"repo":repo,"status":"METADATA_RECOVERED","revision":m["sha"],"gated":m.get("gated"),"training_approved":False}
    except HTTPError as e:
        return {"repo":repo,"status":"STILL_UNAVAILABLE","http_status":e.code,"training_approved":False}

class BoundedRange(io.RawIOBase):
    """Seekable read-only HTTP with strict range and byte limit, no full shard fallback."""
    def __init__(self,url,size,cap=64*1024*1024):
        self.url,self.size,self.cap,self.pos,self.transferred=url,size,cap,0,0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self,offset,whence=0):
        pos=offset if whence==0 else self.pos+offset if whence==1 else self.size+offset
        if not 0<=pos<=self.size: raise ValueError("Invalid seek")
        self.pos=pos;return pos
    def read(self,n=-1):
        if n<0: n=self.size-self.pos
        n=min(n,self.size-self.pos)
        if n==0:return b""
        if self.transferred+n>self.cap: raise ValueError("Sample transfer cap")
        end=self.pos+n-1
        req=Request(self.url,headers={"Range":f"bytes={self.pos}-{end}","Accept-Encoding":"identity","User-Agent":"Vincent-pinned-sample/1"})
        with urlopen(req,timeout=25) as r:
            if r.status!=206 or r.headers.get("Content-Range")!=f"bytes {self.pos}-{end}/{self.size}":
                raise ValueError("Exact range not honored")
            data=r.read(n+1)
        if len(data)!=n:raise ValueError("Range size mismatch")
        self.transferred+=n;self.pos+=n
        return data

def dataset_sample():
    import pyarrow.parquet as pq
    from math_verify import parse,verify
    out={"repo":DATASET,"revision":DATA_REV,"training_approved":False,"external_rows_admitted":0,"status":"SAMPLE_ONLY"}
    try:
        m=metadata(DATASET,"datasets",DATA_REV)
        if m.get("gated") is not False or m.get("private") is not False or (m.get("cardData") or {}).get("license")!="apache-2.0":raise ValueError("Source identity/terms")
        files=[r for r in m.get("siblings",[]) if re.fullmatch(r"data/train-\d+-of-\d+\.parquet",r["rfilename"]) and type(r.get("size")) is int]
        file=min(files,key=lambda r:r["rfilename"]); name=file["rfilename"]
        url="https://huggingface.co/datasets/"+DATASET+"/resolve/"+DATA_REV+"/"+quote(name,safe="/")
        reader=BoundedRange(url,file["size"])
        pf=pq.ParquetFile(reader,pre_buffer=False)
        columns=["problem","answer","generations","correctness_math_verify","source","uuid"]
        if not set(columns)<=set(pf.schema_arrow.names): raise ValueError("Schema mismatch")
        rows=next(pf.iter_batches(batch_size=24,row_groups=[0],columns=columns,use_threads=False)).to_pylist()
        verified=attempted=0; fingerprints=[]; sources={}
        for row in rows:
            source=str(row["source"]);sources[source]=sources.get(source,0)+1
            gold=parse(str(row["answer"]))
            for g,ok in zip(row["generations"] or [],row["correctness_math_verify"] or []):
                if ok is not True or not isinstance(g,str) or len(g)>40000: continue
                attempted+=1
                try:
                    if gold and verify(gold,parse(g)):
                        verified+=1;fingerprints.append(hashlib.sha256(row["problem"].encode()).hexdigest());break
                except Exception:continue
        out.update(file=name,file_bytes=file["size"],transferred_bytes=reader.transferred,rows_inspected=len(rows),generations_checked=attempted,rows_answer_match=verified,source_counts=sources,prompt_sha256s=fingerprints,limitation="Answer agreement only, not full reasoning correctness, trading relevance or rights clearance.")
    except Exception as e:out.update(status="SAMPLE_BLOCKED",error=type(e).__name__,detail=str(e)[:180])
    return out

def tokenizer_probe():
    from transformers import AutoTokenizer
    out={"repo":MODEL,"revision":REV,"model_execution_performed":False,"training_performed":False}
    try:
        m=metadata(MODEL,revision=REV)
        if m.get("gated") is not False or m.get("private") is not False or (m.get("cardData") or {}).get("license")!="apache-2.0":raise ValueError("Model source terms")
        t=AutoTokenizer.from_pretrained(MODEL,revision=REV,trust_remote_code=False)
        messages=[{"role":"user","content":"A paper trade gains 12 USDT before 2 USDT in fees. Calculate net PnL."},{"role":"assistant","content":"Net PnL = 12 - 2 = 10 USDT."}]
        rendered=t.apply_chat_template(messages,tokenize=False,add_generation_prompt=False)
        ids=t.encode(rendered,add_special_tokens=False)
        out.update(status="TOKENIZER_CPU_VERIFIED",token_count=len(ids),harmony_markers="<|start|>" in rendered and "<|channel|>" in rendered,vocab_size=t.vocab_size)
    except Exception as e:out.update(status="TOKENIZER_BLOCKED",error=type(e).__name__,detail=str(e)[:180])
    return out

def run():
    return {"recovery":[recover_model(r) for r in ("mistralai/Mistral-Large-3-675B-Instruct-2512","mistralai/Mistral-Large-4-1T-A52B","moonshotai/Kimi-K3","moonshotai/Kimi-K3.1-Pro","meta-models/Muse-Spark-Open-816B-A42B","meta-models/Muse-Spark-Open-816B-A42B-NVFP4")],"dataset_recovery":dataset_recovery(),"frontier_sample":dataset_sample(),"student_cpu":tokenizer_probe()}
if __name__=="__main__":
    print(json.dumps(run(),indent=2))
