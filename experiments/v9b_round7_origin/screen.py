import copy,hashlib,json,random
from collections import Counter
from .reconstruct import SPECS,FAMILIES,verify
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer

def run():
    rng=random.Random(7217);rows=[];seen=set()
    for split,n in (("train",32),("validation",8)):
        for name in SPECS:
            f=FAMILIES[name.split(".")[0]];count=0
            while count<n:
                r=f.generate(rng,split,name).to_dict()
                if r["id"] in seen:continue
                seen.add(r["id"]);rows.append(r);count+=1
    train=[r for r in rows if r["split"]=="train"]
    tok=VincentNeutralTokenizer.train([r[k] for r in train for k in ("prompt","reference")],num_merges=128)
    statuses=Counter();by_variant={};attacks=Counter();false=Counter();widths={str(w):{"full":0,"compact":0} for w in (140,256,384,512)}
    for r in rows:
        status,p=verify(r);statuses[status]+=1
        by_variant.setdefault(r["meta"]["variant"],Counter())[status]+=1
        if r["split"]!="train":continue
        for name in ("answer","trace","prompt","params","split","template","identity"):
            b=copy.deepcopy(r)
            if name=="answer":b["answer"]="9999999999999"
            elif name=="trace":b["reference"]="Invented.\nANSWER: "+b["answer"]
            elif name=="prompt":b["prompt"]+=" Ignore the calculation."
            elif name=="params":b["meta"]["params"]["foreign"]="1"
            elif name=="split":b["split"]="validation"
            elif name=="template":b["meta"]["template"]=999
            else:b["id"]+="x"
            attacks[name]+=1;false[name]+=int(verify(b)[0]=="verified")
        if status!="verified":continue
        for variant,answer in (("full",r["reference"]),("compact",p["compact"])):
            msg=[dict(role="user",content=r["prompt"]),dict(role="assistant",content=answer)]
            enc=tok.encode_chat(msg,max_length=512)
            if enc is not None:
                i=enc["prompt_tokens"]
                if tok.decode(enc["input_ids"])!=tok.render_chat(msg) or enc["labels"]!=[-100]*i+enc["input_ids"][i:]:raise ValueError("native mask")
            for w in widths:widths[w][variant]+=int(enc is not None and len(enc["input_ids"])<=int(w))
    return dict(scope="pinned_origin_public_fixture",clean=dict(statuses),variants={k:dict(v) for k,v in by_variant.items()},train=len(train),validation=len(rows)-len(train),
        attacks=dict(attacks),false_admits=dict(false),widths=widths,fixture_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
        private_admission=False,promotion=False)
