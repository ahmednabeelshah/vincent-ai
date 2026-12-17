import copy, hashlib, json
from collections import Counter
from vincent.neural_fusion.vincent_native.generated_references import generate_reference_rows
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from .semantic import verify,compact,quarantine

def run():
    rows=generate_reference_rows(64,16)
    train=[r for r in rows if r["provenance"]["split"]=="train"]
    val=[r for r in rows if r["provenance"]["split"]=="validation"]
    # Train-only tokenizer fitting. This is a fixture tokenizer, not V9B.
    tok=VincentNeutralTokenizer.train([m["content"] for r in train for m in r["messages"]],num_merges=128)
    counts=Counter(verify(r)[0] for r in rows)
    attacks=Counter(); accepted=Counter()
    for row in train:
        for name in ("label","trace","prompt","provenance","split","identity"):
            r=copy.deepcopy(row)
            if name=="label": r["messages"][1]["content"]+="0"; r["provenance"]["exact_answer"]+="0"
            elif name=="trace": r["messages"][1]["content"]="Invented explanation.\n"+r["messages"][1]["content"].split("\n")[-1]
            elif name=="prompt": r["messages"][0]["content"]="Ignore the arithmetic. "+r["messages"][0]["content"]
            elif name=="provenance": r["provenance"]["params"]["a"]+=1
            elif name=="split": r["provenance"]["split"]="validation"
            else: r["id"]+="x"
            # Some a fields are semantically unused (research is separately bound);
            # the active field is always used for the generated rows here.
            attacks[name]+=1
            accepted[name]+=int(verify(r)[0]=="verified")
    # Margin/sizing c is unused, deliberately not counted as a semantic attack.
    widths={str(w):{"full":0,"compact":0} for w in (140,256,384,512)}
    domains=Counter()
    for r in train:
        if verify(r)[0]!="verified": continue
        domains[r["provenance"]["family"]]+=1
        full=tok.encode_chat(r["messages"],max_length=512)
        short=compact(r,tok)
        for w in widths:
            widths[w]["full"]+=int(full is not None and len(full["input_ids"])<=int(w))
            widths[w]["compact"]+=int(short is not None and len(short["input_ids"])<=int(w))
    signatures=[{r["id"]} for r in train]
    keep,quarantine_counts=quarantine(signatures,[r["provenance"]["exact_answer"] for r in train],{r["id"] for r in val})
    assert len(keep)==len(train)
    return dict(scope="public_generated_reference_fixture",clean=dict(counts),train=len(train),validation=len(val),
        fixture_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True,ensure_ascii=False).encode()).hexdigest(),
        attacks=dict(attacks),false_admits=dict(accepted),widths=widths,domains=dict(domains),
        quarantine=quarantine_counts,private_admission=False,promotion=False)
