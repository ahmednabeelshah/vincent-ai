import os
os.environ.update(CUDA_VISIBLE_DEVICES="",NUMBA_THREADING_LAYER="workqueue",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1")
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
import torch, json, time, resource, hashlib, random, sys
from pathlib import Path
from torch.utils.checkpoint import checkpoint
from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation,build_29_dataset_readiness_ledger
from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks
from vincent.neural_fusion.build_trading_corpus import normalized
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(261216)
t0=time.monotonic()
vol=Path(sys.argv[1]);out=Path(sys.argv[2])
model,tok,manifest=restore_expanded_checkpoint(vol/'native_sampled_recovery_v9b')
params=dict(model.named_parameters()); buffers=dict(model.named_buffers())
def digest(t): return hashlib.sha256(memoryview(t.detach().contiguous().numpy()).cast('B')).hexdigest()
def hashes(ts):return {n:digest(t) for n,t in ts.items()}
before=hashes(params); frozen=hashes(buffers)
train,_=load_verified_trading_corpus(vol/'native_unification_inputs_v2/corpus')
val,_=load_pinned_validation(vol/'native_unification_inputs_v2/validation')
hist,panel=build_panels(train,val); dev=fresh_tasks(seed=261219,per_family=4)
assert panel["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"
assert len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers())==56 and len(model.state_dict())==645
assert build_29_dataset_readiness_ledger()['total_datasets']==29
forbidden={normalized(r['prompt']) for r in hist+dev}
forbidden.update(normalized(r['messages'][0]['content']) for r in val)
for i in random.Random(261216).sample(range(len(train)),len(train)):
    row=train[i]
    if normalized(row['messages'][0]['content']) in forbidden:continue
    e=tok.encode_chat(row['messages'],max_length=256)
    if e and 20<=len(e['input_ids'])<=180 and e['prompt_tokens']<len(e['input_ids'])-2:break
else:raise RuntimeError("no data")
ids=e['input_ids'];x=torch.tensor([ids]);y=x.clone();y[:,:e['prompt_tokens']]=-100
print('restore',len(params),len(buffers),len(ids),flush=True)
model.train()
with torch.no_grad():
    ref=model(x,labels=y); ref_logits=ref['logits'].clone(); ref_loss=float(ref['loss'])
    del ref
def replay():
    h=model.embed(x); aux=h.new_zeros(())
    for layer in model.layers:
        def call(h,layer=layer):
            a,b,_=layer(h);return a,b
        h,a=checkpoint(call,h,use_reentrant=True,preserve_rng_state=True)
        aux=aux+a
    logits=model.lm_head(model.final_norm(h))
    ce=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,model.vocab_size),y[:,1:].reshape(-1),ignore_index=-100)
    return logits,ce+.01*aux/len(model.layers)
t=time.monotonic();logits,loss=replay();fwd=time.monotonic()-t
assert torch.equal(logits.detach(),ref_logits) and float(loss.detach())==ref_loss
t=time.monotonic();loss.backward();bwd=time.monotonic()-t
nonzero=[n for n,p in params.items() if p.grad is not None and p.grad.count_nonzero().item()]
assert all(p.grad is not None for p in params.values())
norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
opt=torch.optim.AdamW(params.values(),lr=1e-5,foreach=False,fused=False)
t=time.monotonic();opt.step();update=time.monotonic()-t
opt.zero_grad(set_to_none=True)
changed=[n for n,p in params.items() if digest(p)!=before[n]]
assert hashes(buffers)==frozen
# Save private, recoverable optimizer and trainable state atomically.
temp=out.with_suffix('.tmp');state={"model_parameters":{n:p.detach() for n,p in params.items()},"optimizer":opt.state_dict(),"rng":torch.get_rng_state(),"completed_steps":1,"parent_manifest":manifest,"data_index":i,"seed":261216}
with temp.open('wb') as fh:torch.save(state,fh);fh.flush();os.fsync(fh.fileno())
os.replace(temp,out)
with out.open('rb') as f: checkpoint_sha=hashlib.file_digest(f,'sha256').hexdigest()
del state,opt,loss,logits
with torch.no_grad():post=float(model(x,labels=y)['loss'])
report={"source":"392092c69206d98e55fa701b90a9ef6f50af0316","optimizer_steps":1,"parameters":len(params),"nonzero_gradients":len(nonzero),"changed":len(changed),"parameter_elements":sum(p.numel() for p in params.values()),"changed_elements_capacity":sum(params[n].numel() for n in changed),"buffer_count":len(buffers),"buffers_unchanged":True,"state_entries":len(model.state_dict()),"banks":27,"blocks":56,"dataset_registrations":29,"reference_loss":ref_loss,"post_training_loss":post,"replay_forward_bitwise":True,"gradient_norm":float(norm),"sequence_tokens":len(ids),"supervised_tokens":int((y!=-100).sum()),"fwd_seconds":fwd,"bwd_seconds":bwd,"optimizer_seconds":update,"wall_seconds":time.monotonic()-t0,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"private_recovery_sha256":checkpoint_sha,"accuracy_tested":False,"exact_prompt_exclusion":True,"gradient_parity_tested":False,"integrated_engine_executed":False}
print(json.dumps(report),flush=True)
out.with_suffix('.json').write_text(json.dumps(report,indent=2))
