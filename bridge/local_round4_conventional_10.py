import os
os.environ.update(CUDA_VISIBLE_DEVICES="",NUMBA_THREADING_LAYER="workqueue",OMP_NUM_THREADS="4",MKL_NUM_THREADS="4",OPENBLAS_NUM_THREADS="1",HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1")
os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:4]))
import torch,json,time,resource,hashlib,random,sys,math
from pathlib import Path
from torch.utils.checkpoint import checkpoint
from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation,build_29_dataset_readiness_ledger
from vincent.neural_fusion.paired_checkpoint_eval import build_panels,fresh_tasks
from vincent.neural_fusion.build_trading_corpus import normalized
torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(261216)
t0=time.monotonic()
vol=Path(sys.argv[1]);out=Path(sys.argv[2]);report_path=out.with_suffix('.json')
model,tok,manifest=restore_expanded_checkpoint(vol/'native_sampled_recovery_v9b')
params={n:p for n,p in model.named_parameters() if p.requires_grad};buffers=dict(model.named_buffers())
def digest(t):return hashlib.sha256(memoryview(t.detach().contiguous().numpy()).cast('B')).hexdigest()
def hashes(ts):return {n:digest(t) for n,t in ts.items()}
before=hashes(params);frozen=hashes(buffers)
train,_=load_verified_trading_corpus(vol/'native_unification_inputs_v2/corpus')
val,_=load_pinned_validation(vol/'native_unification_inputs_v2/validation')
hist,panel=build_panels(train,val);dev=fresh_tasks(seed=261219,per_family=4)
assert panel["task_sha256"]=="99a721b9441baa50dd880fc54cacaaeb18b968a3fa87053931467e31e60b91ec"
assert len(params)==395 and len(buffers)==256 and len(model.peer_ids)==27 and sum(len(p.blocks) for _,p in model.iter_peers())==56 and len(model.state_dict())==645
assert build_29_dataset_readiness_ledger()['total_datasets']==29
forbidden={normalized(r['prompt']) for r in hist+dev}
forbidden.update(normalized(r['messages'][0]['content']) for r in val)
examples=[];seen=set(forbidden)
for i in random.Random(261216).sample(range(len(train)),len(train)):
 row=train[i];key=normalized(row['messages'][0]['content'])
 if key in seen:continue
 e=tok.encode_chat(row['messages'],max_length=256)
 if e and 20<=len(e['input_ids'])<=140 and e['prompt_tokens']<len(e['input_ids'])-2:
  seen.add(key);examples.append((i,e))
 if len(examples)==10:break
assert len(examples)==10, len(examples)
print('restored',len(params),len(buffers),'sequence lengths',[len(e['input_ids']) for _,e in examples],flush=True)
model.train();opt=torch.optim.AdamW(params.values(),lr=1e-5,foreach=False,fused=False)
steps=[];nonzero=set();parity=None
def tensors(e):
 x=torch.tensor([e['input_ids']]);y=x.clone();y[:,:e['prompt_tokens']]=-100;return x,y
def replay(x,y):
 h=model.embed(x);aux=h.new_zeros(())
 for layer in model.layers:
  def call(h,layer=layer):
   a,b,_=layer(h);return a,b
  h,a=checkpoint(call,h,use_reentrant=True,preserve_rng_state=True);aux=aux+a
 logits=model.lm_head(model.final_norm(h))
 ce=torch.nn.functional.cross_entropy(logits[:,:-1].reshape(-1,model.vocab_size),y[:,1:].reshape(-1),ignore_index=-100)
 return logits,ce+.01*aux/len(model.layers)
for j,(idx,e) in enumerate(examples):
 if j and time.monotonic()-t0+max(x['seconds'] for x in steps)+25>290:break
 x,y=tensors(e);t=time.monotonic()
 if j==0:
  with torch.no_grad():
   ref=model(x,labels=y);ref_logits=ref['logits'].clone();ref_loss=float(ref['loss']);del ref
 t1=time.monotonic();logits,loss=replay(x,y);fwd=time.monotonic()-t1
 if j==0:
  parity=bool(torch.equal(logits.detach(),ref_logits) and float(loss.detach())==ref_loss);assert parity;del ref_logits
 v=float(loss.detach());t1=time.monotonic();loss.backward();bwd=time.monotonic()-t1
 assert all(p.grad is not None for p in params.values())
 nonzero.update(n for n,p in params.items() if p.grad.count_nonzero().item())
 norm=torch.nn.utils.clip_grad_norm_(list(params.values()),1.,foreach=False,error_if_nonfinite=True)
 t1=time.monotonic();opt.step();optim=time.monotonic()-t1
 opt.zero_grad(set_to_none=True);del logits,loss
 steps.append(dict(step=j+1,loss=v,tokens=x.numel(),supervised_tokens=int((y!=-100).sum()),gradient_norm=float(norm),forward_seconds=fwd,backward_seconds=bwd,optimizer_seconds=optim,seconds=time.monotonic()-t))
 print(json.dumps(steps[-1]),flush=True)
# Persist completed state atomically, including data indices and exact RNG.
changed=[n for n,p in params.items() if digest(p)!=before[n]]
assert hashes(buffers)==frozen
state=dict(model_parameters={n:p.detach() for n,p in params.items()},optimizer=opt.state_dict(),rng=torch.get_rng_state(),completed_steps=len(steps),parent_manifest=manifest,data_indices=[i for i,e in examples],seed=261216)
temp=out.with_suffix('.tmp')
with temp.open('xb') as f:torch.save(state,f);f.flush();os.fsync(f.fileno())
os.replace(temp,out)
with out.open('rb') as f:checkpoint_sha=hashlib.file_digest(f,'sha256').hexdigest()
# Validate serialized checkpoint parameter and optimizer data from mmap without a second resident copy.
del state,opt
loaded=torch.load(out,map_location='cpu',weights_only=True,mmap=True)
assert loaded['completed_steps']==len(steps) and all(digest(loaded['model_parameters'][n])==digest(p) for n,p in params.items())
assert len(loaded['optimizer']['state'])==len(params) and all(int(v['step'])==len(steps) for v in loaded['optimizer']['state'].values())
del loaded
report=dict(source="392092c69206d98e55fa701b90a9ef6f50af0316",base_branch_commit="a4a1162db5047de30c2ba55e782643fc5f39e0cc",candidate="conventional full-model masked supervised AdamW activation replay",optimizer_steps=len(steps),target_steps=10,steps=steps,trainable_tensors=len(params),nonzero_gradient_tensors=len(nonzero),changed_tensors=len(changed),parameter_elements=sum(p.numel() for p in params.values()),changed_elements_capacity=sum(params[n].numel() for n in changed),buffer_count=len(buffers),buffers_unchanged=True,state_entries=len(model.state_dict()),banks=27,blocks=56,dataset_registrations=29,replay_forward_bitwise=parity,wall_seconds=time.monotonic()-t0,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,private_recovery_sha256=checkpoint_sha,private_recovery_bytes=out.stat().st_size,local_reload_tensor_hashes_verified=True,optimizer_step_counts_verified=True,cross_session_recovery_verified=False,accuracy_tested=False,gradient_parity_tested=False,integrated_engine_executed=False,exact_prompt_exclusion=True)
report_path.write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
