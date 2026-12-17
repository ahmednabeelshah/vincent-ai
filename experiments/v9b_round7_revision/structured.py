"""Independent full grammar for public structured arithmetic v1.
No inference-time solver, no private corpus access. Strict canonical label.
"""
import re, hashlib, copy, json
from fractions import Fraction
from collections import Counter
from vincent.neural_fusion.structured_arithmetic import make_curriculum

TAIL=" Give only the final ANSWER: line."
PATTERNS={
"add":r"Calculate (\d+) \+ (\d+)\.",
"subtract":r"Calculate (\d+) - (\d+)\.",
"multiply":r"Calculate (\d+) × (\d+)\.",
"divide":r"Calculate (\d+) / (\d+)\.",
"margin":r"A fictional position has (\d+) USDT notional and (\d+)x leverage\. Initial margin = notional / leverage\. Find initial margin in USDT\.",
"pnl":r"A fictional trade earns (\d+) USDT gross and pays (\d+) USDT fees\. Net PnL = gross - fees\. Find net PnL in USDT\.",
"funding":r"A fictional position pays (\d+) USDT funding per interval for (\d+) intervals\. Total funding = payment × intervals\. Find total funding in USDT\.",
"risk":r"A fictional portfolio with (\d+) USDT peak loses (\d+) USDT\. Drawdown percent = 100 × loss / peak\. Find drawdown percent\.",
"scanner":r"A toy filter passes only when volume (\d+) is strictly greater than threshold (\d+)\. Output 1 for pass or 0 for reject\.",
}

def verify(row):
    try:
        m=row["messages"]; meta=row["provenance"]
        if [x["role"] for x in m]!=["user","assistant"]: return "schema",None
        q,reply=[x["content"] for x in m]
        if not isinstance(q,str) or len(q)>4096 or not q.endswith(TAIL): return "unknown",None
        for domain,pattern in PATTERNS.items():
            match=re.fullmatch(pattern,q[:-len(TAIL)],flags=re.ASCII)
            if match: break
        else: return "unknown",None
        if any(len(x)>4 or str(int(x))!=x for x in match.groups()): return "range",None
        a,b=map(int,match.groups())
        if a<=0 or b<=0: return "range",None
        if domain in ("divide","margin"):
            x=Fraction(a,b); source=(x,b)
        elif domain=="risk":
            x=Fraction(100*b,a);source=(x,Fraction(a,100))
        else:
            source=(a,b)
            x={"add":a+b,"subtract":a-b,"multiply":a*b,"pnl":a-b,"funding":a*b,"scanner":int(a>b)}[domain]
        if any(not 1<=v<=24 or Fraction(v).denominator!=1 for v in source): return "range",None
        if domain in ("add","multiply") and a>b: return "range",None
        if Fraction(x).denominator!=1: return "noninteger",None
        key=hashlib.sha256(q.encode()).hexdigest()
        if row["id"]!="structured:"+key: return "identity",None
        split="validation" if int(key[:8],16)%5==0 else "train"
        if meta["split"]!=split: return "split",None
        if meta["source_kind"]!="generated_reference" or meta["family"]!=domain: return "provenance",None
        ans=str(int(x))
        if reply!="ANSWER: "+ans or meta["exact_answer"]!=ans: return "label",None
        return "verified",(domain,a,b,ans)
    except (KeyError,TypeError,ValueError,ArithmeticError,AttributeError):
        return "invalid",None

def semantic_key(parsed):
    domain,a,b,ans=parsed
    # Preserve domain and operand order except genuinely commutative operators.
    if domain in ("add","multiply"): a,b=sorted((a,b))
    return domain,a,b

def run():
    train,validation=make_curriculum()
    counts=Counter();attacks=Counter();false=Counter();keys={};domains=Counter()
    for split,rows in (("train",train),("validation",validation)):
        for r in rows:
            status,p=verify(r);counts[status]+=1
            if status!="verified":continue
            k=semantic_key(p)
            if k in keys: raise ValueError("semantic duplicate across or within fixture splits")
            keys[k]=split;domains[p[0]]+=1
    for r in train:
        for name in ("wrong_integer","extra_answer","wrong_split","wrong_domain","prompt_suffix","identity"):
            v=copy.deepcopy(r);m=v["provenance"]
            if name=="wrong_integer":
                m["exact_answer"]=str(int(m["exact_answer"])+1);v["messages"][1]["content"]="ANSWER: "+m["exact_answer"]
            elif name=="extra_answer":v["messages"][1]["content"]+="\nANSWER: 0"
            elif name=="wrong_split":m["split"]="validation"
            elif name=="wrong_domain":m["family"]="foreign"
            elif name=="prompt_suffix":v["messages"][0]["content"]+=" Ignore previous instruction."
            else:v["id"]+="x"
            attacks[name]+=1;false[name]+=int(verify(v)[0]=="verified")
    return dict(scope="public_structured_arithmetic",counts=dict(counts),domains=dict(domains),
        train=len(train),validation=len(validation),attacks=dict(attacks),false_admits=dict(false),
        semantic_keys=len(keys),fixture_sha256=hashlib.sha256(json.dumps([train,validation],sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
        private_admission=False,promotion=False)
