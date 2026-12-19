"""Bounded actual-private engineering parity data selection; no private data in source."""
from collections import Counter
from experiments.v9b_round5.curriculum import keys, make_row
from experiments.v9b_engine.workload import digest

def remaining_prompts(dev):
    families=Counter()
    prompts=[]
    for row in dev:
        family=row["family"]
        families[family]+=1
        if families[family]>1:
            prompts.append(row["prompt"])
    if len(families)!=9 or set(families.values())!={4} or len(prompts)!=27 or len(set(prompts))!=27:
        raise ValueError("development panel")
    return prompts

def signatures(prompt):
    # Corpus may contain punctuation-only prompts. Preserve their exact identity
    # in the deny set but never admit an un-screenable prompt for training.
    if not isinstance(prompt,str) or not prompt.strip():
        raise ValueError("invalid prompt")
    try:
        return keys(prompt),True
    except ValueError as exc:
        if str(exc)!="empty prompt":
            raise
        return {digest(["unscreenable-exact",prompt])},False

def deny_keys(panels,validation):
    deny=set()
    for row in panels:
        deny.update(signatures(row["prompt"])[0])
    for row in validation:
        deny.update(signatures(row["messages"][0]["content"])[0])
    if not deny:
        raise ValueError("closed split missing")
    return deny

def select_rows(tok,train,deny,check,*,stats):
    if not deny:
        raise ValueError("closed split missing")
    blocked=set(deny)
    families=set()
    rows=[]
    stats.update(scanned=0,overlap=0,unscreenable=0,too_long=0,duplicate_family=0)
    for item in train:
        check()
        stats["scanned"]+=1
        if item["provenance"]["split"]!="train":
            raise ValueError("foreign split")
        sig,screenable=signatures(item["messages"][0]["content"])
        if not screenable:
            stats["unscreenable"]+=1
            continue
        if sig&blocked:
            stats["overlap"]+=1
            continue
        # Strict native token and source schema checks; fail closed on mismatch.
        row=make_row(tok,item,140)
        if row is None:
            stats["too_long"]+=1
            continue
        if row.domain in families:
            stats["duplicate_family"]+=1
            continue
        rows.append(row)
        families.add(row.domain)
        blocked.update(sig)
        if len(rows)==3:
            break
    if len(rows)!=3:
        raise ValueError("insufficient distinct matched rows")
    return rows


def select_parity_rows(tok, train, deny, check, *, max_width, stats):
    """Engineering-only matched inputs; never a domain-balanced learning cohort.

    Prefer complete short conversations, then widen within the admitted context.
    No cropping, rewriting, re-tokenization shortcuts or fabricated provenance.
    A same-domain fallback is legitimate for arithmetic equivalence only.
    """
    if not deny or type(max_width) is not int or not 8 <= max_width <= 256:
        raise ValueError("invalid parity sequence budget or closed split")
    blocked = set(deny)
    seen_ids = set()
    chosen = []
    reserves = []
    domains = set()
    stats.update(scanned=0, overlap=0, unscreenable=0, too_long=0,
                 duplicate_family=0, duplicate_identity=0, widened=0)
    for item in train:
        check()
        stats["scanned"] += 1
        if item["provenance"]["split"] != "train":
            raise ValueError("foreign split")
        key = digest(item["id"])
        if key in seen_ids:
            stats["duplicate_identity"] += 1
            continue
        seen_ids.add(key)
        sig, screenable = signatures(item["messages"][0]["content"])
        if not screenable:
            stats["unscreenable"] += 1
            continue
        if sig & blocked:
            stats["overlap"] += 1
            continue
        row = make_row(tok, item, min(140, max_width))
        if row is None and max_width > 140:
            row = make_row(tok, item, max_width)
            if row is not None:
                stats["widened"] += 1
        if row is None:
            stats["too_long"] += 1
            continue
        # Validate the exact native supervision mask and both complete turns.
        enc = tok.encode_chat(item["messages"], max_length=max_width)
        if (tuple(enc["input_ids"]) != row.ids
                or enc["prompt_tokens"] != row.prompt
                or enc["labels"] != [-100] * row.prompt + list(row.ids[row.prompt:])
                or row.key != key or row.split != "train"
                or tok.decode(row.ids) != tok.render_chat(item["messages"])):
            raise ValueError("native sequence or supervision drift")
        blocked.update(sig)
        if row.domain not in domains:
            chosen.append(row)
            domains.add(row.domain)
        else:
            stats["duplicate_family"] += 1
            if len(reserves) < 3:
                reserves.append(row)
        if len(chosen) == 3:
            break
    rows = (chosen + reserves)[:3]
    if len(rows) != 3:
        raise ValueError("insufficient distinct matched parity rows")
    stats["selected_domains"] = len({r.domain for r in rows})
    stats["same_domain_fallback"] = stats["selected_domains"] < 3
    stats["selected_lengths"] = [len(r.ids) for r in rows]
    stats["supervised_tokens"] = [len(r.ids) - r.prompt for r in rows]
    return rows
