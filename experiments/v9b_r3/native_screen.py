"""Isolated native diagnostic library. No provider client or writes. Caller supplies frozen model."""
from contextlib import contextmanager
from decimal import Decimal
import hashlib
import numpy as np
from gates import INV, DOMAINS, require, digest
from attribution import intervene, scan, B
from native_probe import tensor_batch
from sidecar import IsolatedReadout

def fingerprint(torch,model,guard):
    h=hashlib.sha256()
    for k,v in model.state_dict().items():
        guard()
        h.update(k.encode())
        h.update(v.detach().contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    return h.hexdigest()

def batch(torch,model,tok,rows):
    return tensor_batch(torch,tok,[(x,False) for x in rows],next(model.parameters()).device)

def measures(logits,mask,labels):
    z=logits.float()
    lp=z.log_softmax(-1).gather(-1,labels[...,None]).squeeze(-1)
    scores=lp.masked_fill(~mask,0).sum(1)/mask.sum(1)
    hits=((z.argmax(-1)==labels)|~mask).all(1)
    return scores,hits

def mapping(torch,model,tok,mods,data,guard):
    batches=[batch(torch,model,tok,data[k]) for k in ("map_a","map_b")]
    def measure(keys):
        scores=[]; hits=[]
        with intervene(mods,keys):
            for ids,mask,labels in batches:
                guard()
                score,hit=measures(model(ids)["logits"],mask,labels)
                scores.append(score); hits.append(hit)
        return tuple(torch.stack(v).cpu().numpy().reshape(2,4,4) for v in (scores,hits))
    ids=batches[0][0]
    ref=model(ids,omit_peer=INV["sources"][0]["repo"])["logits"]
    with intervene(mods,("P01",)):
        require(torch.equal(model(ids)["logits"],ref),"native omission mismatch")
    return scan(measure)

def stage_trace(torch,model,tok,rows,guard):
    """Intervene on attention and last hidden layer. Gold prefixes here are diagnostics only."""
    out={}
    attn={"layer_"+str(i):m.attn for i,m in enumerate(model.layers)}
    for domain in DOMAINS:
        group=[x for x in rows if x["domain"]==domain]
        ids,mask,labels=batch(torch,model,tok,group)
        guard()
        full=model(ids)
        scores,hits=measures(full["logits"],mask,labels)
        require(torch.isfinite(scores).all().item(),"nonfinite")
        att={}
        for name in attn:
            guard()
            with intervene(attn,[name]):
                lp,_=measures(model(ids)["logits"],mask,labels)
            att[name]=float((scores-lp).mean())
        h=full["hidden"]
        lens=mask.long().sum(1)
        first=mask.long().argmax(1)
        idx=torch.arange(len(group),device=ids.device)
        # Match the answer-relative position across different prompts, clamp
        # at the donor's last answer position. Padded tokens are never donors.
        pos=(torch.arange(ids.shape[1],device=ids.device)[None,:]-first[:,None]).clamp_min(0)
        donor=idx.roll(1)
        picks=first[donor,None]+torch.minimum(pos,lens[donor,None]-1)
        z=model.lm_head(h[donor[:,None],picks])
        swapped,_=measures(z,mask,labels)
        head=full["logits"][idx,first]
        require(torch.allclose(model.lm_head(h)[idx,first],head,rtol=1e-5,atol=1e-5),"head parity")
        target=labels[idx,first]
        rank=(head>head.gather(1,target[:,None])).sum(1)+1
        require(torch.equal(model(ids)["logits"],full["logits"]),"disabled drift")
        out[domain]=dict(rows=len(group),answer_roundtrips=len(group),tokens=int(mask.sum()),
             conditional_hits=int(hits.sum()),mean_logp=float(scores.mean()),
             first_token_rank_mean=float(rank.float().mean()),attention_delta=att,
             shuffled_hidden_delta=float((scores-swapped).mean()))
    return out

def decode(torch,model,tok,rows,guard,keys=(),mods=None,limit=24):
    """Same generation limit for raw, answer-prefix and shuffled prompt controls."""
    from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    guard()
    prompts=[r["prompt"] for r in rows]
    wrap=IsolatedReadout(model,numeric_answer)
    def greedy():
        return [r["generated_text"] for r in batch_greedy(model,tok,prompts,max_new_tokens=limit,
                                                         batch_size=4,progress_check=guard)]
    base=greedy()
    repairs=[wrap.apply(q,t,enabled=True)[0] for q,t in zip(prompts,base)]
    prompt_only=tok.encode("ANSWER: ")
    require(tok.decode(prompt_only)=="ANSWER: " and len(prompt_only)<limit,"prefix bound")
    def prefix(q):
        seq=tok.encode(tok.render_chat([dict(role="user",content=q)],add_generation_prompt=True))
        require(len(seq)+limit<=model.max_seq_len,"prompt bound")
        ans=list(prompt_only)
        while len(ans)<limit:
            guard()
            x=torch.tensor([seq+ans],device=next(model.parameters()).device)
            z=model(x)["logits"][0,-1]
            require(torch.isfinite(z).all().item(),"nonfinite prefix logits")
            ans.append(int(z.argmax()))
            if ans[-1] in (tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]): break
        return tok.decode(ans,skip_special_tokens=True)
    assisted=[prefix(q) for q in prompts]
    valid=lambda s:numeric_answer(s) is not None
    def keep(values): return [s if valid(s) else t for s,t in zip(base,values)]
    arms=dict(parent=base,format=repairs,prefix=assisted,fallback=keep(assisted),
              shuffled=keep(assisted[1:]+assisted[:1]))
    if keys:
        # Compare against a same-size deterministic negative subgraph on identical examples.
        require(mods and len(keys)<=len(B)//2,"routing bound")
        neg=[k for k in B if k not in keys][:len(keys)]
        for label,selected in (("routed",keys),("control",neg)):
            with intervene(mods,selected,1.25):
                arms[label]=keep(greedy())
        require(greedy()==base,"route did not restore")
    def scores(answers):
        return np.array([numeric_answer(s)==Decimal(str(x["answer"])) for s,x in zip(answers,rows)])
    ref=scores(base)
    out={}
    for label,values in arms.items():
        pred=scores(values)
        out[label]=dict(n=len(rows),parsed=sum(map(valid,values)),correct=int(pred.sum()),
            wins=int((pred&~ref).sum()),lost=int((ref&~pred).sum()),
            by_domain={k:sum(int(ok) for ok,x in zip(pred,rows) if x["domain"]==k) for k in DOMAINS},
            answer_digest=digest(values))
        if label!="prefix": require(out[label]["lost"]==0,"valid reply lost")
    return out
