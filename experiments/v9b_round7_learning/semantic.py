"""Independent exact prompt grammar and arithmetic oracle for public v1 references.
Unknown formats are quarantined, not guessed. No private corpus admission.
"""
import hashlib
import re
from collections import Counter
from decimal import Decimal, localcontext, ROUND_HALF_UP

TAIL=" Give the result rounded to four decimal places on a final ANSWER: line."
GRAMMARS={
"funding":r"A hypothetical long perpetual has fixed notional (\d+) USDT, pays (\d+) basis points each funding interval, and is held for (\d+) intervals\. Ignore all other costs\. Find total funding paid in USDT\.",
"margin":r"In a simplified isolated margin calculation, notional is (\d+) USDT and leverage is (\d+)x\. Ignore maintenance margin and fees\. Find initial margin in USDT\.",
"microstructure":r"A fictitious order book has best bid (\d+) and best ask (\d+)\. Compute the full quoted spread in basis points of midpoint\.",
"pnl":r"A hypothetical position has (\d+) units, gross gain (\d+) USDT per unit and total cost (\d+) USDT per unit\. Find net PnL in USDT\.",
"research":r"A paper-only experiment has (\d+) winning and (\d+) losing closed observations, no ties\. Calculate win rate in percent, not expected profitability\.",
"risk":r"A fictitious paper portfolio peaks at (\d+) USDT and then loses (\d+) USDT\. Calculate the drawdown from that peak as a positive percent\.",
"scanner":r"A toy scanner accepts only if final volume (\d+) is at least threshold (\d+) and price metric (\d+) is strictly greater than (\d+)\. Output 1 for pass, 0 for reject\. This is a logic exercise, not a trading signal\.",
"sizing":r"A fictitious risk-budget exercise assigns (\d+) USDT total loss budget and (\d+) USDT loss per unit\. Ignore fees, slippage and lot rounding\. Calculate units allowed by this simplified formula\.",
}

def parse(prompt):
    if not isinstance(prompt,str) or len(prompt)>4096 or not prompt.endswith(TAIL):
        return None
    for domain,pattern in GRAMMARS.items():
        m=re.fullmatch(pattern,prompt[:-len(TAIL)],flags=re.ASCII)
        if m:
            nums=tuple(int(x) for x in m.groups() if len(x)<=9)
            if len(nums)!=len(m.groups()) or min(nums)<=0:
                return None
            return domain,nums
    return None

def solve(domain,v):
    with localcontext() as ctx:
        ctx.prec=60
        x=tuple(Decimal(i) for i in v)
        a,b=x[:2]
        if domain=="funding": ans=a*b*x[2]/10000
        elif domain in ("margin","sizing"): ans=a/b
        elif domain=="microstructure":
            if b<=a: raise ValueError("invalid spread")
            ans=(b-a)*10000/((a+b)/2)
        elif domain=="pnl": ans=a*(b-x[2])
        elif domain=="research": ans=a*100/(a+b)
        elif domain=="risk":
            if b>a: raise ValueError("loss exceeds peak")
            ans=b*100/a
        elif domain=="scanner":
            threshold,price,volume=b,x[2],x[3]
            if a!=volume: raise ValueError("inconsistent repeated volume")
            ans=Decimal(int(a>=threshold and price>a))
        else: raise ValueError("unsupported grammar")
        ans=ans.quantize(Decimal("0.0001"),rounding=ROUND_HALF_UP)
        return format(abs(ans) if ans==0 else ans,"f")

def expected_trace(domain,v):
    a,b=v[:2]
    if domain=="funding": return f"Funding paid = {a} × {b}/10000 × {v[2]}."
    if domain=="margin": return f"Initial margin = {a}/{b}."
    if domain=="microstructure": return f"Midpoint = ({a}+{b})/2. Spread bps = 10000 × {b-a}/midpoint."
    if domain=="pnl": return f"Net PnL = {a} × ({b}−{v[2]})."
    if domain=="research": return f"Win rate = 100 × {a}/({a}+{b})."
    if domain=="risk": return f"Drawdown = 100 × {b}/{a}."
    if domain=="scanner": return f"Check ({a} >= {b}) AND ({v[2]} > {a})."
    if domain=="sizing": return f"Units = {a}/{b}."
    raise ValueError("domain")

def verify(row):
    """Full prompt, full trace, final label, metadata and prompt-derived identity."""
    try:
        m=row["messages"]; meta=row["provenance"]
        if [x["role"] for x in m]!=["user","assistant"]: return "schema",None
        q,a=[x["content"] for x in m]
        parsed=parse(q)
        if parsed is None: return "unknown",None
        domain,v=parsed
        expected=solve(domain,v)
        if row["id"]!="generated:"+hashlib.sha256(q.encode()).hexdigest(): return "identity",None
        if meta["source_kind"]!="generated_reference" or meta["generator"]!="vincent-generated-arithmetic-v1" or meta["family"]!=domain or meta["split"] not in ("train","validation"): return "provenance",None
        p=meta["params"]
        if set(p)!={"a","b","c"} or any(type(i)!=int or i<=0 for i in p.values()): return "provenance",None
        x,y,z=p["a"],p["b"],p["c"]
        vals={"funding":(x,y,z),"margin":(x,y),"microstructure":(x,x+y),"pnl":(x,y,z),"research":(y,z),"risk":(x,y),"scanner":(y,z,x,y),"sizing":(x,y)}
        if vals[domain]!=v or (domain=="research" and x!=y): return "provenance",None
        lo,hi=(1000,10000) if meta["split"]=="train" else (100000,190000)
        if not lo<x<hi: return "split",None
        if a!=expected_trace(domain,v)+"\nANSWER: "+expected or meta["exact_answer"]!=expected: return "label_or_trace",None
        return "verified",(domain,v,expected)
    except (KeyError,TypeError,ValueError,AttributeError,ArithmeticError):
        return "invalid",None

def quarantine(signatures,answers,blocked):
    """Connected components across all matching keys; quarantine every conflicting or blocked component."""
    if len(signatures)!=len(answers): raise ValueError("length")
    parent=list(range(len(answers)))
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    first={}
    for i,keys in enumerate(signatures):
        for k in keys:
            if k in first:
                parent[root(i)]=root(first[k])
            else:
                first[k]=i
    groups={}
    for i in range(len(answers)):
        groups.setdefault(root(i),[]).append(i)
    keep=[]; counts=Counter()
    for group in groups.values():
        if any(not signatures[i] or signatures[i]&blocked for i in group):
            counts["blocked"]+=len(group)
        elif len({answers[i] for i in group})!=1:
            counts["conflict"]+=len(group)
        else:
            keep.append(min(group))
            counts["duplicate"]+=len(group)-1
    return sorted(keep),dict(counts)

def compact(row,tok):
    """Reconstruct only independently verified fixtures; preserve full prompt and canonical exact answer.
    Dropping a rationale is a separate curriculum variant, not truncation or a semantic improvement claim.
    """
    status,data=verify(row)
    if status!="verified" or row["provenance"]["split"]!="train": raise ValueError("unverified or foreign split")
    domain,v,expected=data
    q=row["messages"][0]["content"]
    msgs=[{"role":"user","content":q},{"role":"assistant","content":"ANSWER: "+expected}]
    enc=tok.encode_chat(msgs,max_length=512)
    if enc is None: return None
    p=enc["prompt_tokens"]
    if tok.decode(enc["input_ids"])!=tok.render_chat(msgs) or enc["labels"]!=[-100]*p+enc["input_ids"][p:]:
        raise ValueError("mask drift")
    return enc
