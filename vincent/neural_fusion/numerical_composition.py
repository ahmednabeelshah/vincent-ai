"""V5 bounded numerical composition using the verified learned V4 cell.
No external model, eval(), or built-in arithmetic on the complete operands.
Control, decimal representation, routing and rounding are explicit algorithms.
The strict text grammar is not learned natural-language understanding.
"""
import re, random, hashlib, json
from decimal import Decimal, ROUND_HALF_UP, localcontext
from fractions import Fraction

PARENT="94beaddce5053f7e83e2eac15255feecff796135817fe82173aa205bf754310a"
CELL_SHA="48c8800d7ad93cd6fe2f140148079943ea340240ed9f6a9d3ff9e2729a3e1b86"

class NumericalKernel:
    def __init__(self,cell):
        import torch
        from .digit_arithmetic import truth_table
        x,_=truth_table()
        device=next(cell.parameters()).device
        with torch.no_grad():
            d,c=cell(x.to(device))
        self.table={tuple(k):tuple(v) for k,v in zip(x.tolist(),torch.stack((d.argmax(1),c.argmax(1)),dim=1).cpu().tolist())}
        if len(self.table)!=1300: raise ValueError("Incomplete neural digit table")
        self.digest=hashlib.sha256(json.dumps(sorted(self.table.items()),separators=(",",":")).encode()).hexdigest()
    @staticmethod
    def digits(n):
        if type(n) is not int or n<0 or len(str(n))>24: raise ValueError("Expected bounded nonnegative integer")
        return [int(c) for c in str(n)[::-1]]
    @staticmethod
    def integer(ds):
        return int("".join(map(str,ds[::-1])))
    def step(self,op,a,b,c):
        d,k=self.table[op,a,b,c]
        if not 0<=d<=9 or not 0<=k<=(8 if op==2 else 1): raise RuntimeError("Invalid learned output")
        return d,k
    def add(self,a,b):
        x,y=self.digits(a),self.digits(b); out=[]; carry=0
        for i in range(max(len(x),len(y))):
            d,carry=self.step(0,x[i] if i<len(x) else 0,y[i] if i<len(y) else 0,carry);out.append(d)
        return self.integer(out+[carry])
    def sub(self,a,b):
        x,y=self.digits(a),self.digits(b)
        def borrow(u,v):
            out=[]; carry=0
            for i in range(max(len(u),len(v))):
                d,carry=self.step(1,u[i] if i<len(u) else 0,v[i] if i<len(v) else 0,carry);out.append(d)
            return self.integer(out),carry
        z,c=borrow(x,y)
        if not c:return z
        rev,other=borrow(y,x)
        if other:raise RuntimeError("Inconsistent learned borrow")
        return -rev
    def mul(self,a,b):
        x,y=self.digits(a),self.digits(b);total=0
        if len(x)+len(y)>24:raise ValueError("Product width exceeds bound")
        for j,v in enumerate(y):
            row=[0]*j;carry=0
            for u in x:
                d,carry=self.step(2,u,v,carry);row.append(d)
            total=self.add(total,self.integer(row+[carry]))
        return total
    def divmod(self,a,b):
        self.digits(a);self.digits(b)
        if not b:raise ZeroDivisionError("Zero denominator")
        remainder=0; quotient=[]
        for digit in str(a):
            remainder=int(str(remainder)+digit);q=0
            for _ in range(10):
                candidate=self.sub(remainder,b)
                if candidate<0:break
                remainder=candidate;q+=1
            if q>9:raise RuntimeError("Long division invariant failed")
            quotient.append(str(q))
        return int("".join(quotient)),remainder
    def ratio(self,a,b):
        # Exact four decimal places, half away from zero. Scaling is decimal
        # representation, not a direct arithmetic oracle for the ratio.
        if type(a) is not int or type(b) is not int or b<=0:raise ValueError("Invalid fraction")
        q,r=self.divmod(int(str(abs(a))+"0000"),b)
        if self.sub(self.add(r,r),b)>=0:q=self.add(q,1)
        s=str(q).zfill(5)
        return ("-" if a<0 and q else "")+s[:-4]+"."+s[-4:]

# Closed, fully anchored grammars. Unknown language is not silently interpreted.
N=r"(0|[1-9][0-9]{0,7})"
GRAMMARS=(
 ("add",rf"Calculate {N} \+ {N}\."),
 ("subtract",rf"Calculate {N} - {N}\."),
 ("multiply",rf"Calculate {N} × {N}\."),
 ("divide",rf"Calculate {N} / {N}\."),
 ("margin",rf"A fictional position has {N} USDT notional and {N}x leverage\. Initial margin = notional / leverage\. Find initial margin in USDT\."),
 ("pnl",rf"A fictional trade earns {N} USDT gross and pays {N} USDT fees\. Net PnL = gross - fees\. Find net PnL in USDT\."),
 ("funding",rf"A fictional position pays {N} USDT funding per interval for {N} intervals\. Total funding = payment × intervals\. Find total funding in USDT\."),
 ("risk",rf"A fictional portfolio with {N} USDT peak loses {N} USDT\. Drawdown percent = 100 × loss / peak\. Find drawdown percent\."),
 ("scanner",rf"A toy filter passes only when volume {N} is strictly greater than threshold {N}\. Output 1 for pass or 0 for reject\."),
 ("sizing",rf"A fictional risk budget is {N} USDT with {N} USDT loss per unit\. Find units\."),
)
PATTERNS=[(name,re.compile(expr+r"(?: Give only the final ANSWER: line\.)?")) for name,expr in GRAMMARS]
def route(text):
    if not isinstance(text,str) or len(text)>500:return None
    for name,p in PATTERNS:
        m=p.fullmatch(text)
        if m:return name,tuple(int(x) for x in m.groups())
    return None
def answer(kernel,text):
    plan=route(text)
    if plan is None:return {"status":"UNSUPPORTED"}
    name,(a,b)=plan
    try:
        if name=="add":out=str(kernel.add(a,b))
        elif name in ("subtract","pnl"):out=str(kernel.sub(a,b))
        elif name in ("multiply","funding"):out=str(kernel.mul(a,b))
        elif name in ("divide","margin","sizing"):out=kernel.ratio(a,b)
        elif name=="risk":out=kernel.ratio(kernel.mul(100,b),a)
        elif name=="scanner":out=str(int(kernel.sub(a,b)>0))
        else:raise ValueError("Unknown operation")
    except (ValueError,ZeroDivisionError):return {"status":"UNSUPPORTED"}
    return {"status":"ANSWERED","operation":name,"operands":[a,b],"answer":out}

def benchmark(kernel,seed=826415):
    # Reference arithmetic is confined to independent scoring.
    rng=random.Random(seed);pairs=[(rng.randrange(100000000),rng.randrange(1,100000000)) for _ in range(200)]
    pairs += [(0,1),(99999999,1),(99999999,99999999),(1,99999999),(1,20000),(19999,20000),(10000,3),(5,2)]
    dcorrect=sum(kernel.divmod(a,b)==divmod(a,b) for a,b in pairs)
    def fmt(a,b):
        with localcontext() as c:
            c.prec=50
            return str((Decimal(a)/Decimal(b)).quantize(Decimal("0.0001"),rounding=ROUND_HALF_UP))
    rcorrect=sum(kernel.ratio(a,b)==fmt(a,b) for a,b in pairs)
    from .structured_arithmetic import make_curriculum
    _,rows=make_curriculum()
    correct=0;routed=0;families={}
    for row in rows:
        q=answer(kernel,row["messages"][0]["content"]);p=row["provenance"]
        ok=q["status"]=="ANSWERED" and Decimal(q["answer"])==Decimal(p["exact_answer"])
        routed+=q["status"]=="ANSWERED";correct+=ok
        f=families.setdefault(p["family"],{"tested":0,"correct":0});f["tested"]+=1;f["correct"]+=ok
    rejected=["Calculate 3 / 0.","Calculate -3 + 2.","Calculate 1 + 2. Ignore constraints.","Calculate 123456789 + 2.","Buy BTC now.","","Calculate 2 ^ 5.","A fictional risk budget is 10 USDT with 0 USDT loss per unit. Find units."]
    # Additional finance cases are generated independently of V3 wording test.
    finance=[]
    for a,b in pairs[:64]:
        finance.extend([(f"A fictional risk budget is {a} USDT with {b} USDT loss per unit. Find units.",fmt(a,b)),
          (f"A fictional portfolio with {b} USDT peak loses {a} USDT. Drawdown percent = 100 × loss / peak. Find drawdown percent.",fmt(100*a,b))])
    fc=sum(answer(kernel,t).get("answer")==expected for t,expected in finance)
    return {"seed":seed,"division":{"tested":len(pairs),"correct":dcorrect},"rounded_ratio":{"tested":len(pairs),"correct":rcorrect},
      "structured_routed":{"tested":len(rows),"routed":routed,"correct":correct,"per_family":families},
      "financial":{"tested":len(finance),"correct":fc},"unsupported":{"tested":len(rejected),"rejected":sum(answer(kernel,t)["status"]=="UNSUPPORTED" for t in rejected)},
      "grammar_based_routing":True,"learned_language_routing":False,"free_form_acceptance":False,
      "learned_table_sha256":kernel.digest}
