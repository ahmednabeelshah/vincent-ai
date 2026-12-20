"""Evaluator-side bounded exact/near-overlap screening, never a legal or training gate.

Inputs must be supplied by an independent protected evaluator after lawful
access approval. This module never fetches data, logs rows, or emits the held-out
corpus. Hashes bind canonical row streams; no claim of semantic/paraphrase-proof
decontamination is made.
"""
import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from fractions import Fraction

def _tokens(s, limit):
    if not isinstance(s,str) or not s.strip() or len(s)>limit:
        raise ValueError("invalid or oversized text")
    tokens=tuple(re.findall(r"\w+|[^\w\s]",unicodedata.normalize("NFKC",s).casefold()))
    if not tokens:
        raise ValueError("empty normalized text")
    return tokens

def _grams(tokens,n):
    return {tokens[i:i+n] for i in range(len(tokens)-n+1)}

def _row(row, max_chars):
    if type(row) is not dict or set(row)!={"id","prompt","response"}:
        raise ValueError("invalid exact row schema")
    if not isinstance(row["id"],str) or not 1<=len(row["id"])<=256:
        raise ValueError("invalid row ID")
    return _tokens(row["prompt"],max_chars),_tokens(row["response"],max_chars)

def _update(d,row):
    d.update(json.dumps(row,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode()+b"\n")

def screen(candidates, protected, *, expected_candidate_rows, expected_protected_rows,
           max_chars=32_768, max_work=100_000_000):
    if (any(type(x) is not int or x<1 for x in (expected_candidate_rows,expected_protected_rows,max_chars,max_work))
            or expected_candidate_rows>6_000_000 or expected_protected_rows>100_000):
        raise ValueError("invalid coverage/budget")
    spent=0
    def charge(n):
        nonlocal spent
        spent+=n
        if spent>max_work:
            raise ValueError("contamination audit budget exhausted; no receipt")
    p_hash,c_hash,a_hash=hashlib.sha256(),hashlib.sha256(),hashlib.sha256()
    p_ids=set()
    exact,substrings,near_sets=defaultdict(set),set(),[]
    near_index=defaultdict(set)
    lengths=set()
    for row in protected:
        prompt,response=_row(row,max_chars)
        if row["id"] in p_ids or len(p_ids)>=expected_protected_rows:
            raise ValueError("protected row count or ID mismatch")
        p_ids.add(row["id"]); _update(p_hash,row)
        # Include reference text only when sufficiently long to avoid treating
        # ubiquitous short answer labels as evidence of leakage.
        for tokens in [prompt]+([response] if len(response)>=13 else []):
            n=min(13,len(tokens)); lengths.add(n)
            charge(len(tokens)*2)
            exact[len(tokens)].add(tokens)
            substrings.update(_grams(tokens,n))
            grams=_grams(tokens,5)
            if grams:
                ix=len(near_sets); near_sets.append(grams)
                for gram in grams:
                    near_index[gram].add(ix)
    if len(p_ids)!=expected_protected_rows:
        raise ValueError("incomplete protected coverage")
    seen_ids=set(); seen_prompts=set(); count=accepted=overlap=duplicates=0
    for row in candidates:
        prompt,response=_row(row,max_chars)
        count+=1
        if count>expected_candidate_rows or row["id"] in seen_ids:
            raise ValueError("candidate row count or ID mismatch")
        seen_ids.add(row["id"]); _update(c_hash,row)
        flagged=False
        for tokens in (prompt,response,prompt+response):
            charge(len(tokens)*max(1,len(lengths)))
            if tokens in exact.get(len(tokens),()) or any(
                    _grams(tokens,n)&substrings for n in lengths):
                flagged=True; break
            grams=_grams(tokens,5)
            possible=set()
            for gram in grams:
                posts=near_index.get(gram,())
                charge(len(posts)); possible.update(posts)
            # No top-k truncation: all nonzero-overlap candidates are considered.
            for ix in possible:
                other=near_sets[ix]; charge(len(grams)+len(other))
                num=len(grams&other); den=len(grams|other)
                if den and Fraction(num,den)>=Fraction(13,20):
                    flagged=True; break
            if flagged: break
        if flagged:
            overlap+=1; continue
        key=hashlib.sha256(json.dumps(prompt,ensure_ascii=False,separators=(",",":")).encode()).digest()
        if key in seen_prompts:
            duplicates+=1; continue
        seen_prompts.add(key); accepted+=1; _update(a_hash,row)
    if count!=expected_candidate_rows:
        raise ValueError("incomplete candidate coverage")
    return {"schema":"vincent-contamination-receipt-v1","method":"nfkc-token-exact-contiguous13-or-short-jaccard5-0.65",
            "candidate_rows":count,"protected_rows":len(p_ids),"contamination_checked_rows":count,
            "accepted_rows":accepted,"rejected_rows":overlap+duplicates,"rejected_overlap_rows":overlap,
            "rejected_duplicate_prompt_rows":duplicates,"accepted_overlap_rows":0,
            "candidate_stream_sha256":c_hash.hexdigest(),"protected_evaluation_sha256":p_hash.hexdigest(),
            "filtered_manifest_sha256":a_hash.hexdigest(),"work_units":spent,
            "status":"SCREEN_ONLY_NOT_ADMISSION","requires_independent_semantic_review":True}
