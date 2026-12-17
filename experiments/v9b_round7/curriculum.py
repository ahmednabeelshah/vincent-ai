"""Non-destructive length and semantic audit of training-only corpus.
Existing R6 deny and collision policies remain unchanged; no rows admitted.
No text, IDs, token sequences or per-row hashes in the returned report.
"""
from collections import Counter
from experiments.v9b_round6.data import _pair,_verify,_domain,_normalize
from experiments.v9b_r3.round45_data_boundary import signatures

WIDTHS=(140,256,384,512)

def audit(tok,train,validation,guard):
    if not 0<len(train)<=30509 or not 0<len(validation)<=2069:
        raise ValueError("corpus bound")
    denied=set()
    ids=set()
    for row in validation:
        guard()
        q,_=_pair(row,"validation")
        denied.update(signatures(_normalize(q))[0])
        if row["id"] in ids:
            raise ValueError("duplicate validation identity")
        ids.add(row["id"])
    counts={w:Counter() for w in WIDTHS}
    semantic=Counter()
    first={}
    bad=set()
    candidates=[]
    for i,row in enumerate(train):
        if i%64==0:
            guard()
        q,a=_pair(row,"train")
        if row["id"] in ids:
            raise ValueError("duplicate or validation identity")
        ids.add(row["id"])
        qnorm,anorm=_normalize(q),_normalize(a)
        status=_verify(q,a)
        semantic[status]+=1
        keys,usable=signatures(qnorm)
        if not usable or keys&denied or "<|vincent_" in qnorm or "<|vincent_" in anorm:
            continue
        for k in keys:
            if k in first:
                j,reply=first[k]
                bad.add(i)
                if reply!=anorm:
                    bad.add(j)
            else:
                first[k]=(i,anorm)
        enc=tok.encode_chat(row["messages"],max_length=512)
        if not enc:
            continue
        seq=enc["input_ids"]
        p=enc["prompt_tokens"]
        if not (0<p<len(seq) and enc["labels"]==[-100]*p+list(seq[p:]) and tok.decode(seq)==tok.render_chat(row["messages"])):
            raise ValueError("native mask or roundtrip")
        candidates.append((i,len(seq),status,_domain(qnorm)))
    domains={w:Counter() for w in WIDTHS}
    for i,n,status,domain in candidates:
        if i in bad:
            continue
        for w in WIDTHS:
            if n<=w:
                counts[w][status]+=1
                if status=="verified":
                    domains[w][domain]+=1
    return {"train_rows":len(train),"validation_deny_only":len(validation),
            "semantic":dict(semantic),"widths":{str(w):dict(counts[w]) for w in WIDTHS},
            "verified_domains":{str(w):dict(domains[w]) for w in WIDTHS},
            "semantic_clearance":False,"learning_admitted":False,"optimizer_steps":0}
