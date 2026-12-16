"""Real V9B profile: use only the pinned private assets admitted by local_access."""
import argparse
import json
import resource
import time
from decimal import Decimal
from pathlib import Path

from native_recovery import restore_streamed, head_step


def snapshot():
    from local_access import resources
    r = resources()
    r['process_peak_rss_bytes'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return r


def head_smoke(model, examples, steps, guard):
    import torch
    if not 1 <= steps <= 2 or len(examples) != 2:
        raise ValueError('Require two training microbatches and one or two updates')
    model.eval().requires_grad_(False); model.lm_head.requires_grad_(True)
    weight = model.lm_head.weight; initial = weight.detach().clone()
    optimizer = torch.optim.AdamW(model.lm_head.parameters(), lr=1e-4, foreach=False)
    losses = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        for ids, labels in examples:
            guard()
            with torch.no_grad(): reference = model(ids, labels=labels)['ce_loss'].item()
            loss = head_step(model, ids, labels, optimizer, accumulation=2)
            if loss != reference: raise ValueError('Head-only loss parity failed')
            losses.append(loss)
        if not torch.isfinite(weight.grad).all(): raise ValueError('Nonfinite gradient')
        optimizer.step(); guard()
        if not torch.isfinite(weight).all(): raise ValueError('Nonfinite update')
    if torch.equal(initial, weight): raise ValueError('Head did not update')
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad(): weight.copy_(initial)
    if not torch.equal(initial, weight): raise ValueError('In-memory head restoration failed')
    model.requires_grad_(False)
    return {'updates':steps, 'microbatches':2*steps, 'finite':True, 'loss_parity':True, 'head_restored':True, 'losses':losses, 'full_model_training':False}


def profile(source, lock, volume, steps, max_seconds):
    from local_access import admit, MANIFEST, PANEL, SIZE
    started = time.monotonic()
    def guard():
        if time.monotonic()-started > max_seconds: raise TimeoutError('Profile budget exceeded')
    report = admit(source, volume, lock, baseline=False)
    if report['status'] != 'VERIFIED_PRIVATE_INPUTS_ONLY': return report
    import torch
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint, build_panels, batch_greedy
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus, load_pinned_validation
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    root = Path(volume); checkpoint = root/'native_sampled_recovery_v9b'; inputs = root/'native_unification_inputs_v2'
    train,_ = load_verified_trading_corpus(inputs/'corpus'); val,_ = load_pinned_validation(inputs/'validation')
    tasks,evidence = build_panels(train,val)
    if len(tasks) != 176 or evidence['task_sha256'] != PANEL: raise ValueError('Panel drift')
    chats = [r['messages'] for r in train[:128]] if steps else []
    del train,val
    r = snapshot(); report['before_restore'] = r
    if r['memory_limit'] is None or r['memory_current'] is None or r['memory_limit']-r['memory_current'] < 2*SIZE+512*1024**2:
        report['status']='INSUFFICIENT_OR_UNKNOWN_RESTORE_HEADROOM'; return report
    torch.set_num_threads(min(2,r['affinity'])); guard(); t=time.monotonic()
    model,tok,_ = restore_streamed(checkpoint); model.eval().requires_grad_(False); guard()
    banks=[p for _,p in model.iter_peers() if isinstance(p,PeerBlockBank)]
    if len(model.peer_ids)!=27 or sum(len(p.blocks) for p in banks)!=56: raise ValueError('Graph drift')
    report.update(trained_model_loaded=True, restore_seconds=time.monotonic()-t, after_restore=snapshot())
    t=time.monotonic()
    out=batch_greedy(model,tok,[x['prompt'] for x in tasks],batch_size=1,progress_check=guard)
    for panel in sorted({x['panel'] for x in tasks}):
        indexes=[i for i,x in enumerate(tasks) if x['panel']==panel]
        for i in {indexes[0],indexes[-1]}:
            guard(); one=model.generate(tok,tasks[i]['prompt'],max_new_tokens=64,temperature=0.0)
            if one['generated_ids']!=out[i]['generated_ids']: raise ValueError('Greedy parity failed')
    score=sum(numeric_answer(o['generated_text'])==Decimal(str(x['expected'])) for x,o in zip(tasks,out))
    del out
    verified_checkpoint(checkpoint,MANIFEST)
    report.update(status='BASELINE_MATCH' if score==12 else 'BASELINE_DRIFT',score=score,tested=176,baseline_verified=score==12,inference_seconds=time.monotonic()-t,after_inference=snapshot(),checkpoint_after_verified=True)
    if steps and score==12:
        r=snapshot(); w=model.lm_head.weight
        if r['memory_limit'] is None or r['memory_current'] is None or r['memory_limit']-r['memory_current'] < 6*w.numel()*w.element_size()+512*1024**2:
            report['status']='INSUFFICIENT_HEAD_TRAINING_HEADROOM'; return report
        examples=[]
        for chat in chats:
            enc=tok.encode_chat(chat,max_length=min(128,model.max_seq_len))
            if enc is not None:
                examples.append((torch.tensor([enc['input_ids']]),torch.tensor([enc['labels']])))
                if len(examples)==2: break
        t=time.monotonic(); report['head_smoke']=head_smoke(model,examples,steps,guard)
        verified_checkpoint(checkpoint,MANIFEST)
        report.update(status='HEAD_SMOKE_VERIFIED',head_training_verified=True,training_seconds=time.monotonic()-t,after_training=snapshot(),checkpoint_after_verified=True)
    report['elapsed_seconds']=time.monotonic()-started
    report['promotion_allowed']=False
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--source',required=True); p.add_argument('--lock',required=True); p.add_argument('--volume',required=True); p.add_argument('--head-steps',type=int,choices=(0,1,2),default=0); p.add_argument('--max-seconds',type=int,default=600); a=p.parse_args()
    if not 60<=a.max_seconds<=7200: p.error('invalid profile budget')
    try:
        r=profile(a.source,a.lock,a.volume,a.head_steps,a.max_seconds)
        print(json.dumps(r,indent=2))
        if r['status'] not in ('BASELINE_MATCH','HEAD_SMOKE_VERIFIED'): raise SystemExit(2)
    except Exception as e:
        p.exit(2,'Profile stopped: '+type(e).__name__+'\n')
