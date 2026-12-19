"""Bounded read-only checkpoint inspection for unified fusion; no source inference.
A header match is not permission or evidence of common ancestry. Sampled raw
bytes establish equality only for the inspected storage representation.
"""
import hashlib,itertools,json,struct,re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
from .fusion_architecture import blueprint
from .phase1_preflight import metadata,BoundedRange
from .source_review import get

HEADER_CAP=8*1024*1024
SAMPLE_CAP=256*1024
TOKEN_CAP=32*1024*1024

def digest(raw):return hashlib.sha256(raw).hexdigest()
def parse_header(raw,size):
    doc=json.loads(raw)
    entries={k:v for k,v in doc.items() if k!="__metadata__"}
    ranges=[]
    for k,v in entries.items():
        a,b=v["data_offsets"]
        if type(a) is not int or type(b) is not int or not 0<=a<=b<=size-8-len(raw):raise ValueError("Invalid tensor extent")
        if not isinstance(v["dtype"],str) or any(type(n) is not int or n<0 for n in v["shape"]):raise ValueError("Invalid tensor schema")
        ranges.append((a,b))
    ranges.sort()
    if any(a<previous for (_,previous),(a,_) in zip(ranges,ranges[1:])):raise ValueError("Overlapping tensor extents")
    return entries

def probe(row):
    repo,rev=row["repo"],row["revision"]
    out={"repo":repo,"revision":rev,"status":"UNRESOLVED","weights_fused":False}
    try:
        m=metadata(repo,revision=rev)
        if m.get("private") is not False or m.get("gated") is not False:
            out["status"]="ACCESS_RESTRICTED";return out
        files={r["rfilename"]:r for r in m["siblings"]}
        def url(name):return "https://huggingface.co/"+repo+"/resolve/"+rev+"/"+quote(name,safe="/")
        cfg=json.loads(get(url("config.json"),cap=2*1024*1024))
        keys=("model_type","hidden_size","intermediate_size","moe_intermediate_size","num_hidden_layers","num_attention_heads","num_key_value_heads","vocab_size","n_routed_experts","num_local_experts","num_experts_per_tok","rope_theta","head_dim")
        out["config_dimensions"]={k:cfg.get(k) for k in keys}
        out["tokenizer_hashes"]={}
        for name in ("tokenizer.json","tokenizer.model","tokenizer_config.json","special_tokens_map.json","chat_template.jinja"):
            if name in files:
                try:out["tokenizer_hashes"][name]=digest(get(url(name),cap=TOKEN_CAP))
                except Exception as e:out["tokenizer_hashes"][name]="UNVERIFIED:"+type(e).__name__
        index=json.loads(get(url("model.safetensors.index.json"),cap=32*1024*1024))["weight_map"]
        if not index or not set(index.values())<=files.keys():raise ValueError("Index mismatch")
        out["tensor_names"]=sorted(index)
        out["shard_hashes"]={name:files[name].get("lfs",{}).get("sha256") for name in sorted(set(index.values()))}
        # Pick shards from two semantically different stable slots, never mirror all weights.
        preferred=[k for k in sorted(index) if re.search(r"(?:^|\.)norm\.weight$|(?:^|\.)input_layernorm\.weight$",k)]
        selected=[]
        for k in preferred+sorted(index):
            n=index[k]
            if n not in selected:selected.append(n)
            if len(selected)==2:break
        out["headers"]={};out["samples"]={};out["range_bytes"]=0;out["range_errors"]={}
        for n in selected:
            try:
                size=files[n]["size"]
                r=BoundedRange(url(n),size,cap=8+HEADER_CAP+SAMPLE_CAP)
                length=struct.unpack("<Q",r.read(8))[0]
                if not 0<length<=HEADER_CAP or length+8>size:raise ValueError("Header cap")
                raw=r.read(length);entries=parse_header(raw,size)
                out["headers"][n]={"sha256":digest(raw),"tensor_count":len(entries),"schema":{k:{"dtype":v["dtype"],"shape":v["shape"]} for k,v in entries.items()}}
                eligible=[k for k in preferred if k in entries and 0<entries[k]["data_offsets"][1]-entries[k]["data_offsets"][0]<=SAMPLE_CAP]
                if eligible:
                    k=eligible[0];v=entries[k];a,b=v["data_offsets"];r.seek(8+length+a)
                    out["samples"][k]={"dtype":v["dtype"],"shape":v["shape"],"bytes":b-a,"sha256":digest(r.read(b-a))}
                out["range_bytes"]+=r.transferred
            except Exception as e:out["range_errors"][n]=type(e).__name__+":"+str(e)[:120]
        out["status"]="HEADER_SAMPLE_VERIFIED" if out["headers"] else "INDEX_ONLY"
    except Exception as e:out.update(error=type(e).__name__,detail=str(e)[:160])
    return out

def compare(a,b):
    ak=set(a.get("tensor_names",[]));bk=set(b.get("tensor_names",[]))
    x=a.get("tokenizer_hashes",{});y=b.get("tokenizer_hashes",{})
    common=set(x)&set(y)
    valid=lambda s:isinstance(s,str) and re.fullmatch(r"[a-f0-9]{64}",s)
    ah={s for s in a.get("shard_hashes",{}).values() if valid(s)};bh={s for s in b.get("shard_hashes",{}).values() if valid(s)}
    sa={k:v for h in a.get("headers",{}).values() for k,v in h["schema"].items()};sb={k:v for h in b.get("headers",{}).values() for k,v in h["schema"].items()}
    same=set(sa)&set(sb);asamp=a.get("samples",{});bsamp=b.get("samples",{})
    sample_common=set(asamp)&set(bsamp)
    return {"sources":[a["repo"],b["repo"]],"index_key_counts":[len(ak),len(bk)],"common_tensor_names":len(ak&bk),"index_names_equal":bool(ak) and ak==bk,
      "tokenizer_files_equal":sorted(k for k in common if valid(x[k]) and x[k]==y[k]),"tokenizer_files_different":sorted(k for k in common if valid(x[k]) and valid(y[k]) and x[k]!=y[k]),
      "publisher_identical_shard_digests":len(ah&bh),"sampled_schema_common":len(same),"sampled_schema_mismatch":sum(sa[k]!=sb[k] for k in same),
      "sampled_exact_tensor_matches":sorted(k for k in sample_common if asamp[k]==bsamp[k]),"sampled_tensor_differences":sorted(k for k in sample_common if asamp[k]!=bsamp[k]),"merge_approved":False}

def run():
    p=blueprint();pairs=[x["sources"] for x in p["pair_screen"] if x["route"] in ("COMPATIBILITY_AUDIT_REQUIRED","COMPATIBILITY_METADATA_INCOMPLETE")]
    names={n for pair in pairs for n in pair}
    rows=[r for r in p["models"] if r["repo"] in names]
    with ThreadPoolExecutor(max_workers=5) as pool:probes=list(pool.map(probe,rows))
    by={r["repo"]:r for r in probes}
    comparisons=[compare(by[a],by[b]) for a,b in pairs]
    # Keep only compact evidence in receipt; large maps are transient.
    for r in probes:
        r["tensor_name_count"]=len(r.pop("tensor_names",[]))
        r["shard_digest_count"]=len(r.pop("shard_hashes",{}))
        for h in r.get("headers",{}).values():h.pop("schema",None)
    return {"status":"BOUNDED_FUSION_COMPATIBILITY_PROBE","all_models_retained":len(p["models"]),"all_datasets_retained":len(p["datasets"]),"pairs":comparisons,"sources":probes,"full_checkpoint_downloaded":False,"training_performed":False}
if __name__=="__main__":print(json.dumps(run(),indent=2))
