"""Read-only public GGUF header/metadata comparison. No tensor payload access,
model loading, untrusted code, credentials, or runtime integration."""
import collections
import hashlib
import json
import math
import re
import struct
import urllib.request
from urllib.parse import urlsplit

LIMIT = 16 * 1024 * 1024
MODELS = [
    ("target", "diablomike20/Claude-Sonnet-5.5", "model.gguf",
     "265b245a8b29da10d83a394828ee15eb930e971912b50d46f6081697ec9dbdcc", 5027783168),
    ("official", "Qwen/Qwen3-8B-GGUF", "Qwen3-8B-Q4_K_M.gguf",
     "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785", 5027783488)
]
class Redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        u = urlsplit(newurl)
        if u.scheme != "https" or not (u.hostname == "huggingface.co" or
                u.hostname.endswith(".huggingface.co") or u.hostname.endswith(".hf.co")):
            raise ValueError("unexpected redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)
OPEN = urllib.request.build_opener(Redirect())
def get(url, limit=2**20):
    with OPEN.open(urllib.request.Request(url, headers={"Accept-Encoding":"identity"}), timeout=25) as f:
        data = f.read(limit+1)
        if len(data)>limit: raise ValueError("metadata too large")
        return data
class Reader:
    def __init__(self, f):
        self.f=f
        self.n=0
    def read(self,n):
        if not 0<=n<=LIMIT-self.n: raise ValueError("header budget")
        b=self.f.read(n)
        if len(b)!=n: raise EOFError("incomplete header")
        self.n+=n
        return b
    def num(self,fmt):
        return struct.unpack("<"+fmt,self.read(struct.calcsize("<"+fmt)))[0]
    def string(self):
        n=self.num("Q")
        if n>2**20: raise ValueError("string bound")
        return self.read(n)
    def value(self,t,depth=0):
        types={0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}
        if t in types: return self.num(types[t])
        if t==8: return self.string()
        if t==9 and depth==0:
            typ=self.num("I"); n=self.num("Q")
            if n>1000000: raise ValueError("array bound")
            # Hash canonical element representations, without emitting any raw
            # tokenizer content, prompt text, or model-provided instructions.
            h=hashlib.sha256()
            for _ in range(n):
                v=self.value(typ,1)
                b=v if isinstance(v,bytes) else repr(v).encode()
                h.update(struct.pack("<Q",len(b))); h.update(b)
            return {"element_type":typ,"count":n,"sha256":h.hexdigest()}
        raise ValueError("unknown metadata type")
def audit(label,repo,file,sha,size):
    api=json.loads(get("https://huggingface.co/api/models/"+repo+"?blobs=true"))
    rev=api["sha"]
    if not re.fullmatch("[0-9a-f]{40}",rev): raise ValueError("revision")
    pointer=get(f"https://huggingface.co/{repo}/raw/{rev}/{file}",4096).decode()
    if f"oid sha256:{sha}" not in pointer or f"size {size}" not in pointer:
        raise ValueError("pointer mismatch")
    print(json.dumps({"label":label,"revision":rev,"files":[x["rfilename"] for x in api["siblings"]],
                      "pointer_sha256":sha,"size":size},sort_keys=True),flush=True)
    req=urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{rev}/{file}",
                               headers={"Range":f"bytes=0-{LIMIT-1}","Accept-Encoding":"identity"})
    with OPEN.open(req,timeout=40) as f:
        if f.status!=206 or f.headers.get("Content-Range")!=f"bytes 0-{LIMIT-1}/{size}":
            raise ValueError("range not strictly honored")
        r=Reader(f)
        if r.read(4)!=b"GGUF": raise ValueError("not GGUF")
        ver=r.num("I")
        if ver not in (2,3): raise ValueError("version")
        nt,nk=r.num("Q"),r.num("Q")
        if not 0<nt<10000 or not 0<nk<10000: raise ValueError("inventory bound")
        md={}
        for _ in range(nk):
            k=r.string().decode("utf8")
            if k in md: raise ValueError("duplicate key")
            t=r.num("I"); v=r.value(t)
            md[k]=v
        ts={}
        for _ in range(nt):
            name=r.string().decode("utf8")
            dim=r.num("I")
            if not 1<=dim<=4 or name in ts: raise ValueError("tensor descriptor")
            shape=[r.num("Q") for _ in range(dim)]
            if any(not 0<x<=2**32 for x in shape): raise ValueError("shape")
            typ,off=r.num("I"),r.num("Q")
            if off>=size: raise ValueError("offset")
            ts[name]=[shape,typ,off]
        # Stop immediately after the final descriptor. Never read tensor data.
        header_bytes=r.n
    scalars={}
    for k,v in md.items():
        if k.startswith("qwen3.") and isinstance(v,(int,float,bool)): scalars[k]=v
        elif k in ("general.file_type","general.quantization_version","general.alignment"): scalars[k]=v
        elif k in ("general.architecture","general.name","general.basename","tokenizer.ggml.model","tokenizer.ggml.pre"):
            scalars[k]=v.decode("utf8",errors="replace")[:200] if isinstance(v,bytes) else v
        elif k in ("tokenizer.ggml.tokens","tokenizer.ggml.merges","tokenizer.ggml.token_type","tokenizer.ggml.scores"):
            scalars[k]=v
        elif k.startswith("tokenizer.ggml.") and isinstance(v,(int,float,bool)): scalars[k]=v
    if label=="target":
        safe={}
        for k,v in md.items():
            if (k.startswith("general.base_model.") or k in ("general.license","general.finetune")):
                safe[k]=v.decode("utf8",errors="replace")[:300] if isinstance(v,bytes) else v
        print(json.dumps({"source_metadata":safe},sort_keys=True),flush=True)
    quant=collections.Counter(x[1] for x in ts.values())
    nparam=sum(math.prod(x[0]) for x in ts.values())
    print(json.dumps({"label":label,"gguf_version":ver,"header_bytes_read":header_bytes,"kv_count":nk,
        "tensor_count":nt,"parameter_elements":nparam,"tensor_type_histogram":quant,
        "metadata":scalars,"tensor_descriptors":{n:[v[0],v[1]] for n,v in ts.items()}},sort_keys=True),flush=True)
    return md,ts
def run():
    # A focused follow-up for omitted source identifiers; do not repeat the
    # official comparator or fetch any candidate tensor payloads.
    audit(*MODELS[0])
    from urllib.parse import urlencode
    query=urlencode({"search":"DeepSeek-R1-0528-Qwen3-8B-abliterated", "limit":50})
    candidates=json.loads(get("https://huggingface.co/api/models?"+query))
    matches=[]
    inspected=0
    for item in candidates:
        repo=item.get("id","")
        if "gguf" not in repo.lower(): continue
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+",repo): continue
        try:
            info=json.loads(get("https://huggingface.co/api/models/"+repo+"?blobs=true"))
        except Exception: continue
        inspected+=1
        for f in info.get("siblings",[]):
            lfs=f.get("lfs") or {}
            if lfs.get("sha256")==MODELS[0][3]:
                matches.append({"repo":repo,"revision":info.get("sha"),"file":f.get("rfilename"),"sha256":lfs["sha256"],"size":lfs.get("size")})
    print(json.dumps({"public_candidate_repositories_inspected":inspected,"exact_lfs_pointer_matches":matches},sort_keys=True),flush=True)
if __name__=="__main__":run()
