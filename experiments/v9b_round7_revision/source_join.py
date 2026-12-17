"""Public fixture contract for joining a stripped reference to immutable source metadata.
No real source opened. An independently registered grammar verifier is required;
metadata and original label equality alone do NOT constitute semantic verification.
"""
import hashlib
import unicodedata
from collections import Counter

def key(prompt):
    return hashlib.sha256(" ".join(unicodedata.normalize("NFKC",prompt).split()).encode()).hexdigest()

def audit(stripped,source,verifiers,deny_keys):
    if len(stripped)>30509 or len(source)>30509:raise ValueError("bounds")
    index={}
    for r in source:
        k=key(r["prompt"])
        if k in index:raise ValueError("ambiguous source")
        index[k]=r
    seen=set();counts=Counter()
    for r in stripped:
        q,a=[m["content"] for m in r["messages"]]
        k=key(q)
        if r["id"]!=k or k in seen:raise ValueError("identity")
        seen.add(k)
        if k in deny_keys:counts["denied"]+=1;continue
        s=index.get(k)
        if not s:counts["missing_source"]+=1;continue
        if s.get("split")!="train" or r["provenance"]["split"]!="train":
            counts["foreign_split"]+=1;continue
        if s.get("prompt")!=q or s.get("response")!=a:
            counts["source_mismatch"]+=1;continue
        meta=s.get("meta",{})
        v=verifiers.get(meta.get("variant"))
        if v is None:counts["unsupported_grammar"]+=1;continue
        counts["verified" if v(q,a,meta.get("params")) is True else "semantic_reject"]+=1
    return dict(counts= dict(counts),private_admission=False,training_performed=False)
