"""Private-only caller supplies exact pinned assets; all rows reconciled, no public text.
Raw real evidence can be absent; report source_missing rather than assume correctness."""
import gzip,hashlib,json,os
from pathlib import Path
from collections import Counter,defaultdict
from .semantics import verify
from experiments.v9b_round7_revision.source_join import key
from experiments.v9b_round7_learning.semantic import quarantine

SYNTH="05bdbfa89ffea125596d8b0387a870c9cf746c0b173f7cfc14799bf065b9a706"
REAL="a44047ea7f36b50f3c2af5fd70c754e4faae63e8adcefe3f094e0c6075acda92"
REAL_V1="8c84bd058689b065f96e9d64c3f600a78c1f775fc4d25d8a759f2142bdf58c91"
AUDIT="dcd79275ac378662dbf926ac4e4353e5103a9106f54d68f112c6ed91fddc3b24"
MD5="9e3e07260727ba9f9f2262a2d4b058f3"
PINS={"data/quant/corpus_v1/train.jsonl.gz":SYNTH,"data/quant/real_v2/train.jsonl":REAL,"data/quant/real_v1/train.jsonl":REAL_V1,"data/rupaiyya_real/research_audit_5cf084a.json":AUDIT}
def asset(root,rel,expected,algo="sha256"):
    root=Path(root).absolute();p=root/rel
    if not p.is_file():return None
    if any(q.is_symlink() for q in (p,*p.parents) if q==root or root in q.parents) or not 0<p.stat().st_size<=1024**3:raise ValueError("unsafe source asset")
    with p.open("rb") as f:
        if hashlib.file_digest(f,algo).hexdigest()!=expected:raise ValueError("source pin drift")
    return p

def rows(path,count):
    if path is None:return []
    opener=gzip.open if path.suffix==".gz" else open
    with opener(path,"rt",encoding="utf-8") as f:
        out=[]
        for line in f:
            if len(line)>200000 or len(out)>=count:raise ValueError("source size")
            out.append(json.loads(line))
    if len(out)!=count:raise ValueError("source count")
    return out

def real_reconstruct(root,source,guard):
    """Rebuild from exact raw export and original training membership.
    Never use validation or test membership for training. Original recorded
    supervision attestation is not regenerated here; compare exact reference
    and source-line provenance, excluding the old dual-verifier metadata.
    """
    from . import real_audit as A,real_items_v2 as R
    v1=asset(root,"data/quant/real_v1/train.jsonl",REAL_V1)
    exp=asset(root,"data/rupaiyya_real/paper_export_20261209.txt",MD5,"md5")
    ap=asset(root,"data/rupaiyya_real/research_audit_5cf084a.json",AUDIT)
    candidates={}
    manifest=Path(root)/"data/rupaiyya_real/paper_export_20261209.manifest.json"
    if v1 is not None and exp is not None and manifest.is_file() and not manifest.is_symlink():
        parsed,info=A.read_export(exp,manifest)
        if info["md5"]!=MD5:raise ValueError("raw export identity")
        trainids={r["meta"]["provenance"]["signal_id"] for r in rows(v1,322) if r["split"]=="train"}
        for sid in sorted(trainids):
            guard()
            for it in R.export_items(parsed[sid],"train",MD5,None):
                candidates[it.id]=it.to_dict()
    if ap is not None:
        its,_=R.audit_items(json.loads(ap.read_text()),AUDIT)
        for it in its:
            if it.split=="train":candidates[it.id]=it.to_dict()
    return candidates

def real_verify(r,rebuilt):
    old=rebuilt.get(r.get("id"))
    if old is None:return "real_evidence_missing",None
    if any(r.get(k)!=old.get(k) for k in ("id","family","split","prompt","answer","answer_kind","tolerance","reference")):return "real_reference_mismatch",None
    def clean(m):
        m=dict(m);p=m.get("provenance")
        if isinstance(p,dict):m["provenance"]={k:v for k,v in p.items() if k!="verified_by"}
        return m
    if clean(r["meta"])!=clean(old["meta"]):return "real_provenance_mismatch",None
    return "verified",dict(family="real",variant=old["meta"]["variant"],compact=None,answer=old["answer"])

def audit(tok,train,validation,protected,raw_root,guard,*,fixture=False,synthetic=None,real=None,rebuilt=None,independent_deny=None):
    from experiments.v9b_r3.round45_data_boundary import signatures
    from experiments.v9b_round6.data import _Protected,_masked,_normalize
    if not fixture:
        if os.getenv("GITHUB_ACTIONS")=="true" or os.getenv("VINCENT_CPU_PROFILE")=="github-public":raise PermissionError("private")
        if len(train)!=30509 or len(validation)!=2069:raise ValueError("pinned corpus")
        synthetic=rows(asset(raw_root,"data/quant/corpus_v1/train.jsonl.gz",SYNTH),29990)
        real=rows(asset(raw_root,"data/quant/real_v2/train.jsonl",REAL),519)
        rebuilt=real_reconstruct(raw_root,real,guard) if real else {}
    elif any(x is None for x in (synthetic,real,rebuilt)):raise ValueError("fixture inputs")
    source={}
    for record in synthetic+real:
        k=key(record["prompt"])
        if k in source:raise ValueError("ambiguous original identity")
        source[k]=record
    known=[t["prompt"] for t in protected]
    # Existing protected fuzzy guard is applied in addition to validation
    # exact/operation/template denial; never consume labels for training.
    firewall=_Protected(known)
    deny=set(independent_deny or ());templates=set()
    for row in validation:
        q=row["messages"][0]["content"];deny.update(signatures(q)[0]);templates.add(_masked(_normalize(q)))
    statuses=Counter();family=Counter();widths={str(w):Counter() for w in (140,256,384,512)}
    identities=set();sigs=[];answers=[];candidates=[];verified=0
    for i,row in enumerate(train):
        if i%32==0:guard()
        q,a=[m["content"] for m in row["messages"]]
        k=key(q)
        if row["id"]!=k or k in identities or row["provenance"]["split"]!="train":raise ValueError("original identity")
        identities.add(k);s=source.get(k)
        if s is None:status,data="source_missing",None
        elif s["split"]!="train" or s["prompt"]!=q or s["reference"]!=a:status,data="source_mismatch",None
        elif row["provenance"]["source_kind"]=="synthetic_reference":status,data=verify(s)
        elif row["provenance"]["source_kind"]=="verified_real_reference":status,data=real_verify(s,rebuilt)
        else:status,data="foreign_source",None
        statuses[status]+=1
        keys,usable=signatures(_normalize(q))
        # Every row, including rejected rows, participates in connected
        # conflict quarantine. No earlier copy can hide a contradictory row.
        if not usable or "<|vincent_" in q or "<|vincent_" in a:keys=set()
        if keys&deny or _masked(_normalize(q)) in templates or firewall.hits(_normalize(q),keys):deny.update(keys)
        sigs.append(keys);answers.append(_normalize(a));candidates.append((row,data))
        if status=="verified":verified+=1
    kept,quarantined=quarantine(sigs,answers,deny)
    if len(kept)+sum(quarantined.values())!=len(train):raise ValueError("quarantine accounting")
    eligible=[]
    for i in kept:
        row,d=candidates[i]
        if d is None:continue
        guard();family[d["family"]]+=1
        encs={}
        for mode,reply in (("full",row["messages"][1]["content"]),("compact",d["compact"])):
            if reply is None:continue
            msgs=[dict(role="user",content=row["messages"][0]["content"]),dict(role="assistant",content=reply)]
            enc=tok.encode_chat(msgs,max_length=512)
            if enc is None:continue
            p=enc["prompt_tokens"]
            if tok.decode(enc["input_ids"])!=tok.render_chat(msgs) or enc["labels"]!=[-100]*p+enc["input_ids"][p:]:raise ValueError("mask")
            encs[mode]=len(enc["input_ids"])
        for w in widths:
            for mode,n in encs.items():
                if n<=int(w):widths[w][mode]+=1
        if set(encs)=={"full","compact"}:
            eligible.append((row,d))
    return dict(scanned=len(train),source_counts={"synthetic":len(synthetic),"real":len(real),"real_rebuilt":len(rebuilt)},statuses=dict(statuses),verified=verified,
                quarantine=quarantined,screened_domains=dict(family),widths={k:dict(v) for k,v in widths.items()},paired_records=len(eligible),
                private_admission=False,training_performed=False),eligible
