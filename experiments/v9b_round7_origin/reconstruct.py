"""Strict subset of original quant source schema; only seven allowlisted variants.
Original prompt and full reference reconstructed using pinned source; independent
third arithmetic oracle recomputes exact result. This is not private admission.
"""
from fractions import Fraction
from decimal import Decimal,localcontext
import hashlib
from .legacy import core,common,funding,margin,pnl,sizing

FAMILIES={x.name:x for x in (funding.Funding(),margin.Margin(),pnl.Pnl(),sizing.Sizing())}
SPECS={
"funding.single":("sym","side","mark","qty","rate"),
"funding.notional_bps":("side","notional","bps","sign","n"),
"margin.initial":("sym","px","qty","lev","fee"),
"pnl.taker_fees":("sym","side","entry","exit","qty","fee"),
"pnl.maker_taker":("sym","side","entry","exit","qty","maker","taker"),
"sizing.fixed_fractional":("sym","side","equity","risk","entry","stop","step"),
"sizing.with_fees":("sym","side","equity","risk","entry","stop","step","fee"),
}
INTS={"side","sign","n","lev"}

def decode(name,raw,split):
    if set(raw)!=set(SPECS[name]):raise ValueError("parameter schema")
    p={}
    for k,v in raw.items():
        if k=="sym":
            if v not in common.SYMBOLS[split]:raise ValueError("symbol split")
            p[k]=v
        elif k in INTS:
            if type(v)!=int:raise ValueError("integer")
            p[k]=v
        else:
            if not isinstance(v,str) or len(v)>40:raise ValueError("rational encoding")
            p[k]=Fraction(v)
            if abs(p[k])>10**12 or p[k].denominator>10**12:raise ValueError("bounds")
    if any(p[k] not in (-1,1) for k in ("side","sign") if k in p):raise ValueError("sign")
    if "n" in p and p["n"] not in (1,2,3):raise ValueError("n")
    if "lev" in p and p["lev"] not in (1,2,3,5,10,20,25,50):raise ValueError("lev")
    if any(p[k]<=0 for k in ("qty","mark","notional","bps","px","entry","exit","equity","risk","stop","step") if k in p):raise ValueError("nonpositive")
    if name.startswith("sizing.") and (p["entry"]-p["stop"])*p["side"]<=0:raise ValueError("stop direction")
    if "fee" in p and p["fee"]<0:raise ValueError("fee")
    return p

def third(name,p):
    if name=="funding.single":
        n=p["qty"]*p["mark"];r=p["rate"]/100
        return -p["side"]*n*r, f"Funding cash flow = {-p['side']} × {core.fmt(p['qty'])} × {core.fmt(p['mark'])} × {core.fmt(p['rate'])}/100."
    if name=="funding.notional_bps":
        v=-p["side"]*p["sign"]*p["notional"]*p["bps"]*p["n"]/10000
        return v, f"Signed funding = {-p['side']*p['sign']} × {core.fmt(p['notional'])} × {core.fmt(p['bps'])} × {p['n']} / 10000."
    if name=="margin.initial":
        n=p["qty"]*p["px"];v=n*(Fraction(1,p["lev"])+p["fee"]/10000)
        return v,f"Required balance = {core.fmt(p['qty'])} × {core.fmt(p['px'])} × (1/{p['lev']} + {core.fmt(p['fee'])}/10000)."
    if name.startswith("pnl."):
        e,x,q,s=p["entry"],p["exit"],p["qty"],p["side"]
        a,b=(p["fee"],p["fee"]) if name=="pnl.taker_fees" else (p["maker"],p["taker"])
        v=q*(s*(x-e)-(e*a+x*b)/10000)
        return v,f"Net = {core.fmt(q)} × ({s} × ({core.fmt(x)} − {core.fmt(e)}) − ({core.fmt(e)} × {core.fmt(a)} + {core.fmt(x)} × {core.fmt(b)})/10000)."
    if name.startswith("sizing."):
        e,x=p["entry"],p["stop"];budget=p["equity"]*p["risk"]/100
        f=p.get("fee",Fraction(0));per=abs(e-x)+(e+x)*f/10000
        lot=p["step"];v=(budget//(per*lot))*lot
        return v,f"Risk budget = {core.fmt(p['equity'])} × {core.fmt(p['risk'])}/100; per-unit loss = |{core.fmt(e)} − {core.fmt(x)}| + ({core.fmt(e)} + {core.fmt(x)}) × {core.fmt(f)}/10000; size = floor(budget / (loss × {core.fmt(lot)})) × {core.fmt(lot)}."
    raise ValueError("unsupported")

def verify(row):
    try:
        meta=row["meta"];name=meta["variant"];split=row["split"]
        if name not in SPECS:return "unsupported",None
        if split not in ("train","validation"):return "split",None
        family=FAMILIES[name.split(".")[0]];v=family.variant(name)
        if row["family"]!=family.name or v.holdout or meta.get("holdout_variant") is not False:return "provenance",None
        p=decode(name,meta["params"],split)
        if meta["params"]!=core._jsonable(p):return "noncanonical",None
        bands=v.band_params()
        if meta["band_params"]!={k:[lo,hi] for k,(lo,hi) in bands.items() if k in p}:return "band",None
        if any(core.band_split(p[k],lo,hi)!=split for k,(lo,hi) in bands.items()):return "band",None
        if meta.get("source")!={"kind":"synthetic","generator":"vincent.quant.tasks."+family.name,"version":core.VERSION}:return "source",None
        tid=meta["template"];templates=dict(v.templates_for(split))
        if type(tid)!=int or tid not in templates:return "template",None
        body=templates[tid].format(**v.fields(p)).strip()
        if row["prompt"] not in {body+"\n\n"+i for i in core.INSTRUCTIONS[split]}:return "prompt",None
        h=hashlib.sha256((name+"\n"+row["prompt"]).encode()).hexdigest()[:12]
        if row["id"]!=f"q1-{split[:2]}-{name}-{h}":return "identity",None
        sol=v.solve(p)
        exact,trace=third(name,p)
        if not v.accept(p,sol) or not core.agree(sol,v.alt(p)) or exact!=Fraction(sol.exact or sol.answer):return "oracle",None
        if row["answer"]!=sol.answer or row["answer_kind"]!=sol.kind or row.get("tolerance")!=sol.tolerance or meta.get("exact")!=sol.exact:return "label",None
        if row["reference"]!=core.reference_text(sol.steps,sol.answer) or not core.check(core.Item.from_dict(row),row["reference"]).correct:return "trace",None
        # Keep prompt unchanged, preserve a formula and canonical exact answer.
        # Never claim the compact variant is equivalent for learning.
        compact=core.reference_text([trace],sol.answer)
        return "verified",dict(family=family.name,variant=name,compact=compact,answer=sol.answer)
    except (KeyError,ValueError,TypeError,ArithmeticError,AttributeError,AssertionError,IndexError):
        return "invalid",None
