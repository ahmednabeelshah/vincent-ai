"""Frozen checkpoint diagnostic. No optimizer, writes, promotion, or external inference."""
from collections import Counter
from contextlib import contextmanager, nullcontext
from decimal import Decimal
from pathlib import Path
import hashlib,json,re,time

MANIFEST="bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
PANEL="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"
VOLUME=Path("/Volumes/workspace/default/vincent_checkpoints")
CHECKPOINT=VOLUME/"native_sampled_recovery_v9b"

def classify(text,expected,parser):
    expected=Decimal(str(expected))
    parsed=parser(text)
    if parsed is not None:
        return "correct" if parsed==expected else "parsed_wrong"
    m=re.fullmatch(r"\s*(?:answer:\s*)?([+-]?\d+(?:\.\d+)?)\s*",text,flags=re.I)
    if m:
        return "format_only_correct" if Decimal(m.group(1))==expected else "format_and_value_wrong"
    return "unparsed_other"

def aggregate(rows,outputs,parser):
    if len(rows)!=len(outputs) or not rows:
        raise ValueError("Incomplete evaluation")
    families={}
    for row,out in zip(rows,outputs):
        c=families.setdefault(row["family"],Counter())
        c[classify(out["generated_text"],row["expected"],parser)]+=1
        c["tested"]+=1
    total=Counter()
    for c in families.values(): total.update(c)
    return {"overall":dict(total),"families":{k:dict(v) for k,v in families.items()}}

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def answer_span(tok, prompt, text, max_length):
    e=tok.encode_chat([{"role":"user","content":prompt},{"role":"assistant","content":text}],max_length=max_length)
    if not e: raise ValueError("Token bound")
    ids,p=e["input_ids"],e["prompt_tokens"]
    # The actual render_chat appends end-of-turn AND EOS.
    end=tok.special_to_id["<|vincent_end|>"]
    eos=tok.eos_token_id
    if not 0<p<len(ids)-2 or ids[-2:]!=[end,eos] or tok.decode(ids[p:-2])!=text:
        raise ValueError("Tokenizer roundtrip")
    return ids,p

def run(*, device="cuda", volume=VOLUME, max_seconds=None, threads=2, progress=None):
    def stage(name):
        if progress is not None: progress(name)
    stage("IMPORTS")
    import torch
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint,build_panels,batch_greedy,fresh_tasks
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from vincent.neural_fusion.build_trading_corpus import normalized
    if device not in ("cpu","cuda") or type(threads) is not int or not 1<=threads<=8:
        raise ValueError("Device or thread bound")
    if device=="cpu":
        if max_seconds is None: max_seconds=7200
        if type(max_seconds) is not int or not 60<=max_seconds<=14400: raise ValueError("CPU time bound")
    else:
        if max_seconds not in (None,900): raise ValueError("GPU scientific bound unchanged")
        max_seconds=900
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or "A10G" not in torch.cuda.get_device_name(0):
            raise RuntimeError("One authorized A10G required")
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    t0=time.monotonic()
    def guard():
        if time.monotonic()-t0>max_seconds: raise RuntimeError("Diagnostic time bound exceeded; no partial acceptance")
    torch.set_num_threads(threads)
    volume=Path(volume)
    checkpoint=volume/"native_sampled_recovery_v9b"
    stage("CHECKPOINT_VERIFY")
    io_report={}
    if device=="cpu":
        from experiments.v9b_r3.cpu_acceleration import verified_hashes
        def cpu_hashes(paths):
            hashes,report=verified_hashes(paths,threads)
            io_report.update(report)
            return hashes
        verified_checkpoint(checkpoint,MANIFEST,hash_many=cpu_hashes)
    else:
        verified_checkpoint(checkpoint,MANIFEST)
    stage("PINNED_INPUTS")
    inputs=volume/"native_unification_inputs_v2"
    train,_=load_verified_trading_corpus(inputs/"corpus")
    val,_=load_pinned_validation(inputs/"validation")
    stage("PANEL_IDENTITY")
    historical,evidence=build_panels(train,val)
    if len(historical)!=176 or evidence["task_sha256"]!=PANEL:
        raise ValueError("Historical panel mismatch")
    dev=fresh_tasks(seed=261219,per_family=4)
    forbidden={normalized(x["prompt"]) for x in historical}
    forbidden.update(normalized(r["messages"][0]["content"]) for r in train+val)
    if any(normalized(r["prompt"]) in forbidden for r in dev):
        raise ValueError("Exact prompt overlap")
    stage("MODEL_RESTORE")
    model,tok,_=restore_expanded_checkpoint(checkpoint)
    banks=[p for _,p in model.iter_peers() if isinstance(p,PeerBlockBank)]
    if len(model.peer_ids)!=27 or sum(len(p.blocks) for p in banks)!=56:
        raise ValueError("Parent graph mismatch")
    model.eval().requires_grad_(False).to(device)
    # Validate all answer boundaries before expensive generation.
    small=list({r["family"]:r for r in reversed(dev)}.values())
    if len(small)!=9: raise ValueError("Expected nine diagnostic families")
    encoded=[answer_span(tok,r["prompt"],"ANSWER: "+str(r["expected"]),model.max_seq_len) for r in small]
    stage("CPU_OPTIMIZATION_PROBE")
    if device=="cpu":
        from experiments.v9b_r3.cpu_runtime import frozen_cache
        probe=torch.tensor([encoded[0][0][:-1]],device=device)
        cache_context=frozen_cache(model,probe)
    else:
        cache_context=nullcontext({})
    with torch.inference_mode(),cache_context as optimization:
        def generate(rows):
            return batch_greedy(model,tok,[r["prompt"] for r in rows],batch_size=4,progress_check=guard)
        stage("CONDITIONAL_RANKS")
        width=max(len(ids)-1 for ids,p in encoded)
        x=torch.tensor([ids[:-1]+[tok.pad_token_id]*(width-len(ids)+1) for ids,p in encoded],device=device)
        rank_method=None
        rank_report={}
        def measure(omit=None,swap=False):
            nonlocal rank_method,rank_report
            guard()
            out=model(x,omit_peer=omit)
            logits=out["logits"]
            if swap:
                # Rotate donor states at the same relative answer position.
                h=out["hidden"]
                z=[]
                for i,(ids,p) in enumerate(encoded):
                    donor=(i+1)%len(encoded)
                    d,q=encoded[donor]
                    pos=torch.arange(len(ids)-p-2,device=device).clamp_max(len(d)-q-3)+q-1
                    z.append(model.lm_head(h[donor,pos]))
            else: z=[logits[i,p-1:len(ids)-3] for i,(ids,p) in enumerate(encoded)]
            values=[]
            for i,((ids,p),l) in enumerate(zip(encoded,z)):
                l=l.float()
                target=torch.tensor(ids[p:-2],device=device)
                if len(l)!=len(target) or not torch.isfinite(l).all(): raise ValueError("Conditional shape/finiteness")
                if device=="cpu" and rank_method is None:
                    from experiments.v9b_r3.cpu_acceleration import select_rank_kernel
                    rank_method,rank_report=select_rank_kernel(l,target,threads)
                if rank_method is None:
                    rank=(l>l.gather(1,target[:,None])).sum(1)+1
                else:
                    rank=rank_method(l,target)
                lp=l.log_softmax(-1).gather(1,target[:,None]).squeeze(1)
                values.append({"family":small[i]["family"],"mean_logp":float(lp.mean()),"first_token_rank":int(rank[0]),"all_top1":bool((rank==1).all())})
            return values,out["routing_weights"]
        baseline,routing=measure()
        stage("HISTORICAL_GENERATION")
        hist=aggregate(historical,generate(historical),numeric_answer)
        if hist["overall"].get("correct",0)!=12: raise ValueError("Historical score mismatch")
        stage("DEVELOPMENT_GENERATION")
        development=aggregate(dev,generate(dev),numeric_answer)
        stage("CONDITIONAL_RANKS")
        def compare(values):
            d=[b["mean_logp"]-a["mean_logp"] for a,b in zip(baseline,values)]
            return {"mean_logp_delta":sum(d)/len(d),"improved":sum(v>0 for v in d),"worsened":sum(v<0 for v in d),"rows":len(d)}
        shuffled=compare(measure(swap=True)[0])
        stage("PEER_ABLATIONS")
        peers={p:compare(measure(omit=p)[0]) for p in model.peer_ids}
        stage("BLOCK_ABLATIONS")
        @contextmanager
        def mute(bank,i):
            original=bank.gains.detach().clone()
            try:
                bank.gains[i]=0
                yield
            finally: bank.gains.copy_(original)
        blocks={}
        for bank in banks:
            for i,spec in enumerate(model.config["peer_expansion"][bank.repo]):
                with mute(bank,i): result,_=measure()
                blocks[bank.repo+":"+spec["block_id"]]=compare(result)
        if len(blocks)!=56 or measure()[0]!=baseline:
            raise ValueError("Intervention restoration mismatch")
    stage("FINAL_READBACK")
    if device=="cpu": verified_checkpoint(checkpoint,MANIFEST,hash_many=cpu_hashes)
    else: verified_checkpoint(checkpoint,MANIFEST)
    optimization.update(rank_kernels=rank_report,hash_workers=io_report)
    return {"execution_device":device,"status":"V9B_FROZEN_DIAGNOSTIC_COMPLETE","parent_manifest":MANIFEST,"tokenizer_sha256":tok.sha256(),
            "historical_panel":PANEL,"historical":hist,"development":development,"development_digest":digest([r["id"] for r in dev]),
            "conditional_baseline":baseline,"routing_weights":routing,"shuffled_hidden":shuffled,"peer_omissions":peers,"block_omissions":blocks,
            "exact_overlap":0,"semantic_exclusion_verified":False,"restoration_verified":True,"checkpoint_readback":True,"optimizer_steps":0,
            "promotion_allowed":False,"optimization":optimization,"elapsed_seconds":time.monotonic()-t0}
