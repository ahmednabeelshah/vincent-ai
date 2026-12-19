"""Opt-in active-row compaction. Reference generation remains authoritative."""
import torch

@torch.inference_mode()
def compact_greedy(model,tok,prompts,*,max_new_tokens=64,batch_size=4,progress_check=None):
    if not 1<=batch_size<=8 or not 1<=max_new_tokens<=128:
        raise ValueError("generation bounds")
    model.eval()
    dev=next(model.parameters()).device
    stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    encoded=[tok.encode(tok.render_chat([{"role":"user","content":p}],add_generation_prompt=True)) for p in prompts]
    if any(not ids or len(ids)+max_new_tokens>model.max_seq_len for ids in encoded):
        raise ValueError("evaluation context")
    result=[None]*len(prompts)
    stats=dict(forwards=0,executed_rows=0,reference_rows=0,executed_slots=0,reference_slots=0)
    order=sorted(range(len(prompts)),key=lambda i:(len(encoded[i]),i))
    for start in range(0,len(order),batch_size):
        indexes=order[start:start+batch_size]
        seq=[list(encoded[i]) for i in indexes];out=[[] for _ in indexes]
        active=list(range(len(indexes)))
        for _ in range(max_new_tokens):
            if progress_check:progress_check()
            width=max(len(seq[i]) for i in active)
            cur=torch.full((len(active),width),tok.pad_token_id,dtype=torch.long,device=dev)
            for row,i in enumerate(active):cur[row,:len(seq[i])]=torch.tensor(seq[i],dtype=torch.long,device=dev)
            pos=torch.tensor([len(seq[i])-1 for i in active],device=dev)
            logits=model(cur)["logits"][torch.arange(len(active),device=dev),pos,:]
            if not torch.isfinite(logits).all():raise ValueError("nonfinite generation")
            stats["forwards"]+=1;stats["executed_rows"]+=len(active);stats["reference_rows"]+=len(indexes)
            stats["executed_slots"]+=len(active)*width;stats["reference_slots"]+=len(indexes)*max(map(len,seq))
            keep=[]
            for i,n in zip(active,logits.argmax(-1).tolist(),strict=True):
                out[i].append(n);seq[i].append(n)
                if n not in stop:keep.append(i)
            active=keep
            if not active:break
        for i,j in enumerate(indexes):
            result[j]=dict(generated_ids=out[i],generated_text=tok.decode(out[i],skip_special_tokens=True))
    return result,stats
