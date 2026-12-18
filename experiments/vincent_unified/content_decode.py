"""Audited single-stream native content-history incremental candidate.

The native reference remains authoritative. Every generated token is compared
against full-prefix reference computation; fail closed on any mismatch.
Only public fixtures or separately authorized private evaluation.
"""
from time import perf_counter
import torch
from experiments.v9b_r3.cpu_inference_acceleration import _DecodeState,_Runner,decode_plan
from .content_history import CausalContent,ContentCache


@torch.no_grad()
def audited_generate(model,ids,*,steps,atol=1e-3,rtol=1e-4):
    if (model.training or type(steps) is not int or not 1<=steps<=64 or ids.ndim!=2
        or ids.shape[0]!=1 or ids.shape[1]<1 or ids.shape[1]+steps>model.max_seq_len
        or not isinstance(getattr(model,"unified_memory",None),CausalContent)):
        raise ValueError("unsupported native memory decode")
    if atol<0 or rtol<0 or not(atol or rtol):
        raise ValueError("positive tolerance")
    plan=decode_plan(model)
    count=ids.shape[1]+steps
    st=_DecodeState(model,plan,1,count)
    runner=_Runner(model,plan)
    cache=ContentCache(model.unified_memory,count)
    generated=[]; reference_s=0.; decode_s=0.; max_abs=0.
    start=perf_counter()
    h=runner.forward(ids,st,torch.tensor([0]),None,torch.tensor([ids.shape[1]-1]),True,hidden_all=True)
    for event in h.unbind(1):
        enriched=cache.step(event)
    logits=model.lm_head(enriched)
    prefill_s=perf_counter()-start
    cur=ids
    for i in range(steps):
        start=perf_counter()
        ref=model(cur,memory_enabled=True)["logits"][:,-1]
        reference_s+=perf_counter()-start
        if not (torch.isfinite(ref).all() and torch.isfinite(logits).all()
                and torch.allclose(logits,ref,atol=atol,rtol=rtol)):
            raise ValueError("native cache logit audit mismatch")
        max_abs=max(max_abs,float((logits-ref).abs().max()))
        token=logits.argmax(-1,keepdim=True)
        if not torch.equal(token,ref.argmax(-1,keepdim=True)):
            raise ValueError("native cache generated token audit mismatch")
        generated.append(int(token.item()))
        if i==steps-1:break
        start=perf_counter()
        pos=torch.tensor([cur.shape[1]])
        cur=torch.cat((cur,token),1)
        h=runner.forward(token,st,None,pos,None,False,hidden_all=True)
        logits=model.lm_head(cache.step(h[:,0]))
        decode_s+=perf_counter()-start
    return generated,dict(steps=steps,prefill_s=prefill_s,decode_s=decode_s,
        reference_s=reference_s,peak_cache_bytes=st.nbytes()+cache.bytes,
        memory_cache_bytes=cache.bytes,max_abs_logit_error=max_abs,
        audited_every_token=True,single_stream=True)
