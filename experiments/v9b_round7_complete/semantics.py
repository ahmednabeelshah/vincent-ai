"""All train-eligible original variants; strict typed decode, two original distinct
solvers, exact prompt and trace regeneration. Seven earlier variants also have
a third independent oracle and compact formula. No arbitrary equivalence claim."""
import hashlib
from fractions import Fraction
from experiments.v9b_round7_origin.legacy import core,common,funding,margin,pnl,sizing,risk,research,micro,scanner
from experiments.v9b_round7_origin.reconstruct import verify as triple,SPECS as TRIPLE

FAMILIES={x.name:x for x in (funding.Funding(),margin.Margin(),pnl.Pnl(),sizing.Sizing(),risk.Risk(),research.Research(),micro.Micro(),scanner.Scanner())}
VARIANTS={v.name:(f,v) for f in FAMILIES.values() for v in f.variants_for("train")}
# r exact rational serialized as string, i integer, b boolean, s string,
# l list of exact rationals, t list of rational pairs, p position tuples,
# u strategy rows, c scanner config, z three-column bars, ? nullable.
SCHEMAS={
"funding.single":"sym:s side:i mark:r qty:r rate:r",
"funding.multi":"sym:s side:i mark0:r qty:r marks:l rates:l",
"funding.notional_bps":"side:i notional:r bps:r sign:i n:i",
"funding.annualize":("sym:s h:i mode:s rate:r","sym:s h:i mode:s apr:r"),
"funding.horizon":"side:i notional:r rate:r h:i days:i",
"margin.initial":"sym:s px:r qty:r lev:i fee:r",
"margin.effective_leverage":"equity:r pos:p",
"margin.ratio":"sym:s side:i entry:r mark:r lev:i mmr:r qty:r",
"margin.max_qty":"sym:s px:r bal:r lev:i fee:r step:r",
"margin.roe":"sym:s side:i entry:r lev:i mark:r",
"pnl.taker_fees":"sym:s side:i entry:r exit:r qty:r fee:r",
"pnl.maker_taker":"sym:s side:i entry:r exit:r qty:r maker:r taker:r",
"pnl.slippage":"sym:s side:i entry:r exit:r qty:r slip:r fee:r",
"pnl.return_bps":"side:i mv:r dir:i cost:i fund:i?",
"pnl.r_multiple":"sym:s side:i entry:r exit:r qty:r stop:r",
"sizing.fixed_fractional":"sym:s side:i equity:r risk:r entry:r stop:r step:r",
"sizing.with_fees":"sym:s side:i equity:r risk:r entry:r stop:r step:r fee:r",
"sizing.leverage_cap":"sym:s side:i equity:r risk:r entry:r stop:r step:r lev:i",
"sizing.stop_from_risk":"sym:s side:i equity:r risk:r entry:r stop:r step:r qty:r places:i",
"sizing.liq_isolated":"sym:s side:i entry:r lev:i mmr:r qty:r places:i",
"risk.sharpe":"scale:r rets:l k:i",
"risk.max_drawdown":"e0:r eq:l",
"risk.profit_factor":"scale:r pnl:l",
"risk.win_rate":"scale:r pnl:l frac:b",
"risk.expectancy":"wr:r aw:r al:r",
"risk.var_hist":"scale:r rets:l alpha:i",
"risk.es_hist":"scale:r rets:l alpha:i",
"research.threshold_check":"t_scale:r t_min:i pf_min:r dd_max:i rows:u",
"research.cost_flip":"n:i scale:r trades:j cost:i mode:s ask:s thr:r",
"research.multiple_testing":("m:i alpha:r mode:s","m:i alpha:r mode:s ps:l"),
"research.insufficient_sample":"sid:s t_min:i m_min:i pf_min:r trades:i months:i pf:r net:r",
"research.sharpe_tstat":"n:i trials:i z:r sr:r",
"micro.spread_bps":"sym:s bid:r ask:r half:b",
"micro.vwap":"sym:s p0:r trades:t places:i",
"micro.walk_book":"sym:s best:r side:s levels:t qty:r mode:s other:r places:i",
"micro.imbalance":"sym:s scale:r bids:l asks:l",
"micro.taker_buy_ratio":"sym:s vol:r tb:r mode:s",
"micro.volume_z":"sym:s scale:r prev:l last:r",
"scanner.decision":"sym:s close0:r cfg:c mode:s state:b bars:z now_ms:i end_open:i boundary:b",
"scanner.levels":"sym:s side:s close:r cfg:c json_places:i",
"scanner.paper_return":"sym:s side:s pe:r psl:r entry:r tp1:r? exit:r ask:s",
"scanner.exit_event":"side:s entry:r sl:r tp1:r tp2:r px:r has:b",
}

def decode(v,t):
    if t.endswith("?"):return None if v is None else decode(v,t[:-1])
    if t=="r":
        if not isinstance(v,str) or not 0<len(v)<=64:raise ValueError("rational")
        q=Fraction(v)
        if abs(q)>10**16 or q.denominator>10**24:raise ValueError("bound")
        return q
    if t=="i":
        if type(v)!=int or abs(v)>10**15:raise ValueError("integer")
        return v
    if t=="b":
        if type(v)!=bool:raise ValueError("boolean")
        return v
    if t=="s":
        if not isinstance(v,str) or not 0<len(v)<=80:raise ValueError("text")
        return v
    if t=="c":
        if not isinstance(v,dict) or set(v)!=set(scanner.DEFAULT):raise ValueError("config")
        p={k:decode(x,"i" if k=="ttl_seconds" else "r") for k,x in v.items()}
        if p not in [scanner.DEFAULT]+[dict(scanner.DEFAULT,**q) for q in scanner.PROMOTED]:raise ValueError("unknown config")
        return p
    if not isinstance(v,list) or not 0<len(v)<=64:raise ValueError("list")
    if t=="l":return [decode(x,"r") for x in v]
    shapes={"t":"rr","j":"ir","p":"sirr","u":"sirrr","z":"rrr"}
    if t not in shapes:raise ValueError("schema")
    fmt=shapes[t]
    if any(not isinstance(x,list) or len(x)!=len(fmt) for x in v):raise ValueError("row shape")
    return [tuple(decode(a,b) for a,b in zip(x,fmt)) for x in v]

def params(name,raw):
    variants=SCHEMAS[name];variants=(variants,) if isinstance(variants,str) else variants
    for s in variants:
        spec=dict(x.split(":") for x in s.split())
        if set(spec)==set(raw):
            p={k:decode(raw[k],t) for k,t in spec.items()}
            if core._jsonable(p)!=raw:raise ValueError("canonical encoding")
            return p
    raise ValueError("parameter schema")

def verify(row):
    """Return fixed status and internal canonical data. Private caller never emits row data."""
    try:
        meta=row["meta"];name=meta["variant"];split=row["split"]
        if name not in VARIANTS or name not in SCHEMAS:return "unsupported",None
        if split not in ("train","validation"):return "split",None
        f,v=VARIANTS[name]
        if row["family"]!=f.name or meta.get("holdout_variant") is not False:return "provenance",None
        p=params(name,meta["params"])
        if "sym" in p and p["sym"] not in common.SYMBOLS[split]:return "symbol",None
        if "pos" in p and any(a[0] not in common.SYMBOLS[split] for a in p["pos"]):return "symbol",None
        bands={k:[lo,hi] for k,(lo,hi) in v.band_params().items() if k in p}
        if name=="scanner.decision" and meta.get("band_params")=={"close0":[0.00002,0.0001]}:bands=meta["band_params"]
        if meta["band_params"]!=bands:return "bands",None
        for k,(lo,hi) in bands.items():
            value=abs(p[k]) if name=="funding.annualize" else p[k]
            if core.band_split(value,lo,hi)!=split:return "band_split",None
        if name=="scanner.decision":
            if len(p["bars"])!=24 or not scanner.CLOCK[split][0]<=p["now_ms"]<scanner.CLOCK[split][1] or p["end_open"]!=(p["now_ms"]//scanner.STEP-1)*scanner.STEP:return "clock",None
        source={"kind":"synthetic","generator":"vincent.quant.tasks."+f.name,"version":core.VERSION}
        if hasattr(v,"provenance"):source["rule_source"]=v.provenance
        if meta.get("source")!=source:return "source",None
        tid=meta["template"];templates=dict(v.templates_for(split))
        if type(tid)!=int or tid not in templates:return "template",None
        candidates=[p]
        if name=="pnl.return_bps":
            candidates=[dict(p,_fund_phrase=phrase) for phrase in pnl._FUND_PHRASES[split]]
        sol=v.solve(p)
        suffix=" "+core.LABEL_HINT if sol.kind=="label" else " "+core.JSON_HINT if sol.kind=="json" else ""
        if not any(row["prompt"]==templates[tid].format(**v.fields(q)).strip()+"\n\n"+i+suffix for q in candidates for i in core.INSTRUCTIONS[split]):return "prompt",None
        ident=hashlib.sha256((name+"\n"+row["prompt"]).encode()).hexdigest()[:12]
        if row["id"]!=f"q1-{split[:2]}-{name}-{ident}":return "identity",None
        if not v.accept(p,sol) or not core.agree(sol,v.alt(p)):return "oracle",None
        if row["answer"]!=sol.answer or row["answer_kind"]!=sol.kind or row.get("tolerance")!=sol.tolerance or meta.get("exact")!=sol.exact:return "label",None
        if row["reference"]!=core.reference_text(sol.steps,sol.answer) or not core.check(core.Item.from_dict(row),row["reference"]).correct:return "trace",None
        compact=None
        if name in TRIPLE:
            status,q=triple(row)
            if status!="verified":return "third_oracle",None
            compact=q["compact"]
        return "verified",dict(family=f.name,variant=name,compact=compact,answer=sol.answer)
    except (KeyError,ValueError,TypeError,ArithmeticError,AttributeError,AssertionError,IndexError,RuntimeError):
        return "invalid",None
