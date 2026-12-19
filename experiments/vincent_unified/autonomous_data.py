"""General development-cohort compiler, including a market time firewall.

No external dataset retrieval, automatic rights decision, sealed acceptance
access, training or promotion. An independent authority must review actual
provenance/rights, semantic groupings and prior exposure, then provide the
frozen review document and pin through the protected admission channel.
"""
import hashlib
import json
import re
import unicodedata

PARTS=("train","dev","retention")
PIN=re.compile("[0-9a-f]{64}")


def require(ok,why):
    if not ok:raise ValueError(why)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),
        allow_nan=False).encode()).hexdigest()


def valid(x):
    return isinstance(x,str) and PIN.fullmatch(x) is not None


def norm(x):
    return " ".join(unicodedata.normalize("NFKC",x).casefold().split())


def prompt_key(text):
    return digest(norm(text))


def compile_cohorts(raw, review, excluded, tok, *, expected_review, context, generation_limit):
    """Return NativeResearch rows and development-only audit; do not confer approval.

    A matching hash authenticates identity only if externally pinned. It does
    not establish truthful rights receipts or independence. Exclusions are
    deny-only fingerprints, never acceptance answers. All timestamps UTC
    integer seconds, market intervals are inclusive feature-to-outcome spans.
    """
    require(valid(expected_review) and digest(review)==expected_review,"review pin")
    require(set(review)=={"schema","scope","rows_sha256","deny_sha256","sources",
            "rights_receipt","semantics_receipt","prior_exposure_receipt","embargo_seconds"}
            and review["schema"]=="vincent-dev-data-review-1"
            and review["scope"]=="development_only"
            and all(valid(review[k]) for k in ("rights_receipt","semantics_receipt","prior_exposure_receipt")),
            "independent review schema")
    require(isinstance(excluded,list) and len(excluded)<=1000000
            and all(valid(k) for k in excluded) and sorted(set(excluded))==excluded
            and digest(excluded)==review["deny_sha256"],"protected deny fingerprints")
    require(set(raw)==set(PARTS) and digest(raw)==review["rows_sha256"],"frozen row commitment")
    source=review["sources"]
    require(isinstance(source,dict) and 1<=len(source)<=32
            and all(valid(k) and set(v)=={"kind","provenance_receipt","rights_receipt"}
                and v["kind"] in ("reference","market") and valid(v["provenance_receipt"])
                and valid(v["rights_receipt"]) for k,v in source.items()),"reviewed source inventory")
    embargo=review["embargo_seconds"]
    require(type(embargo) is int and 0<=embargo<=365*86400,"embargo")
    require(type(context) is int and 2<=context<=512 and type(generation_limit) is int
            and 1<=generation_limit<context,"generation contract")
    deny=set(excluded)
    keys=set();semantics=set();ids=set();used_sources=set()
    encoded={};spans={};counts={}
    for part in PARTS:
        require(isinstance(raw[part],list) and 1<=len(raw[part])<=256,"bounded cohort")
        out=[];spans[part]=[];counts[part]={}
        for row in raw[part]:
            require(set(row)=={"id","semantic","prompt","answer","source","family","span"},"row schema")
            ident,sem,q,a,s,fam,span=(row[k] for k in ("id","semantic","prompt","answer","source","family","span"))
            require(valid(ident) and valid(sem) and valid(s) and s in source
                    and isinstance(fam,str) and 1<=len(fam)<=64,"source and row identity")
            require(all(isinstance(x,str) and 0<len(x.encode())<=8192 and norm(x)
                    and not any(t in x for t in tok.special_tokens) for x in (q,a)),"safe complete text")
            key=prompt_key(q)
            require(ident not in ids and sem not in semantics and key not in keys
                    and not {ident,sem,key}&deny,"previously exposed or duplicate row")
            ids.add(ident);semantics.add(sem);keys.add(key);used_sources.add(s)
            if source[s]["kind"]=="market":
                require(isinstance(span,list) and len(span)==3
                    and all(type(t) is int and 0<t<2**40 for t in span)
                    and span[0]<=span[1]<span[2] and embargo>=span[2]-span[1],
                    "market feature/decision/outcome horizon and embargo")
                spans[part].append(span)
            else:
                require(span is None,"reference task is not historical market evidence")
            chat=[dict(role="user",content=q),dict(role="assistant",content=a)]
            result=tok.encode_chat(chat,max_length=context)
            require(result is not None and result["prompt_tokens"]+generation_limit<=context
                    and result["supervised_tokens"]<=generation_limit
                    and result["input_ids"][-1]==tok.eos_token_id,"no truncation; complete target")
            out.append(dict(id=ident,semantic=sem,ids=list(result["input_ids"]),labels=list(result["labels"])))
            counts[part][fam]=counts[part].get(fam,0)+1
        encoded[part]=out
    require(used_sources==set(source),"unused or substituted source")
    # Global split ordering even across different coins: avoids correlated
    # cross-asset time overlap. Features and realized outcomes both excluded.
    nonempty=[part for part in PARTS if spans[part]]
    for earlier,later in zip(nonempty,nonempty[1:]):
        require(max(x[2] for x in spans[earlier])+embargo<min(x[0] for x in spans[later]),
                "cross-split market overlap or insufficient embargo")
    return encoded,dict(schema="vincent-dev-data-compiled-1",
        review_pin=expected_review,data_sha256=digest(encoded),tokenizer=tok.sha256(),
        counts=counts,market_rows=sum(map(len,spans.values())),source_count=len(source),
        rights_independently_proven=False,scientific_admission=False,promotion_allowed=False)
