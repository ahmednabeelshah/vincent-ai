"""R2 exclusion listing and tensor construction adapted to CPU only."""
from gates import require

def r1_texts():
    # These modules come exclusively from the checksum-pinned R1 archive.
    from panels import build as pilot, SEEDS as seeds
    from holdout import new_panel
    from second_language import panel
    from challenge import make
    for seed in seeds:
        for key,v in pilot(seed).items():
            if key=="reject":
                yield from v
            else:
                for a,b,_ in v:
                    yield a[0]; yield b[0]
    for groups,neg in (new_panel(),panel()):
        yield from neg
        for group in groups:
            for a,b,_ in group:
                yield a[0]; yield b[0]
    for seed in range(710,722):
        for stress in (True,False):
            demos,queries=make(seed+100*stress,stress)
            for bank in [queries,*demos]:
                for q,_ in bank:
                    yield q

def tensor_batch(torch,tok,items,device="cpu"):
    # Position j predicts j+1. Never include a supervised prompt, padding or trailing EOS.
    require(str(device)=="cpu","CPU tests only")
    enc=[]
    for row,trace in items:
        text=row["trace"] if trace else "ANSWER: "+str(row["answer"])
        record=tok.encode_chat([dict(role="user",content=row["prompt"]),
                                dict(role="assistant",content=text)],max_length=192)
        require(record is not None,"token bound")
        seq=record["input_ids"]; p=record["prompt_tokens"]
        require(p>=3 and seq[-2:]==[tok.special_to_id["<|vincent_end|>"],tok.eos_token_id]
                and tok.decode(seq[p:-2])==text,"tokenization parity")
        enc.append((seq[:-1],p))
    width=max(len(x) for x,_ in enc)
    ids=torch.tensor([x+[tok.pad_token_id]*(width-len(x)) for x,_ in enc],device=device)
    mask=torch.tensor([[p-1<=j<len(x)-1 for j in range(width)] for x,p in enc],device=device)
    labels=torch.roll(ids,-1,dims=1)
    return ids,mask,labels

