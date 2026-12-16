"""Native V9B local CPU diagnostic; never exports model weights or raw replies.
Core functions were executed against the restored trained V9B checkpoint.
Run from the bridge with verified offline dependencies and a separate private volume.
"""
import argparse, json, random, resource, time, os, hashlib
from pathlib import Path
from decimal import Decimal
import torch
import torch.nn.functional as F

def select_encoded(rows,n,seed,maxlen=256):
 rng=random.Random(seed); inds=list(range(len(rows)));rng.shuffle(inds);out=[]
 for i in inds:
  e=tok.encode_chat(rows[i]['messages'],max_length=maxlen)
  if e and len(e['input_ids'])>=12 and sum(v!=-100 for v in e['labels'])>=2:
   out.append(e)
   if len(out)==n:return out
 return out

def capture_features(encs):
    layer=model.layers[-1]
    width=max(len(e['input_ids']) for e in encs)
    x=torch.full((len(encs),width),tok.pad_token_id,dtype=torch.long)
    y=torch.full_like(x,-100)
    for i,e in enumerate(encs):
        x[i,:len(e['input_ids'])]=torch.tensor(e['input_ids'])
        y[i,:len(e['labels'])]=torch.tensor(e['labels'])
    mask=y[:,1:]!=-100
    def pick(t): return t[:,:-1][mask].detach().clone()
    cache={}
    hooks=[layer.register_forward_pre_hook(lambda m,a:cache.update(x=pick(a[0]))),
           layer.attn.register_forward_hook(lambda m,a,o:cache.update(attn=pick(o))),
           layer.moe_norm.register_forward_hook(lambda m,a,o:cache.update(h=pick(o)))]
    for i,p in enumerate(layer.peers):
        hooks.append(p.register_forward_hook(lambda m,a,o,i=i:cache.update({i:pick(o)})))
    try:
        with torch.no_grad():
            o=model(x)['logits']
            base=pick(o); h=cache['h']; residual=cache['x']+cache['attn']
            peer=torch.stack([cache[i] for i in range(layer.num_peers)],dim=1)
            y=y[:,1:][mask]
            g=layer.router(h).softmax(-1)
            mixed=torch.zeros_like(h)
            for i in range(layer.num_peers):mixed=mixed+g[:,i:i+1]*peer[:,i]
            rebuilt=model.lm_head(model.final_norm(residual+mixed))
            diff=float((rebuilt-base).abs().max()); assert torch.allclose(rebuilt,base,atol=1e-4,rtol=1e-5)
            return dict(h=h,residual=residual,peer=peer,y=y,base=base,delta=diff)
    finally:
        for hook in hooks:hook.remove()

def merge_features(features):
 return {k:torch.cat([r[k] for r in features],dim=0) for k in ('h','residual','peer','y','base')}

def logits_for(features,delta,bias=None):
 h=features['h']; p=features['peer']; r=features['residual']
 z=model.layers[-1].router(h)
 if delta is not None:z=z+F.linear(h,delta)
 if bias is not None:z=z+bias
 g=z.softmax(-1); mixed=torch.zeros_like(h)
 for i in range(p.shape[1]):mixed=mixed+g[:,i:i+1]*p[:,i]
 return model.lm_head(model.final_norm(r+mixed))

def metrics(f,z):
 assert torch.isfinite(z).all()
 return {'ce':float(F.cross_entropy(z,f['y']).detach()),'token_accuracy':float((z.argmax(-1)==f['y']).float().mean()),'top1_hits':int((z.argmax(-1)==f['y']).sum()),'tokens':len(f['y'])}

def experiment(kind,steps=40):
 torch.manual_seed(61216)
 d= torch.nn.Parameter(torch.zeros_like(model.layers[-1].router.weight)) if kind=='adaptive' else None
 b= torch.nn.Parameter(torch.zeros(model.layers[-1].num_peers)) if kind=='static' else None
 p=d if d is not None else b
 opt=torch.optim.AdamW([p],lr=0.001,weight_decay=0.01)
 teacher=tf['base'].softmax(-1)
 t=time.monotonic()
 losses=[]
 for step in range(steps):
  opt.zero_grad(set_to_none=True)
  z=logits_for(tf,d,b)
  loss=F.cross_entropy(z,tf['y'])+2.0*F.kl_div(z.log_softmax(-1),teacher,reduction='batchmean')
  loss.backward()
  assert torch.isfinite(p.grad).all()
  opt.step(); losses.append(float(loss.detach()))
 assert p.detach().abs().max()>0
 out={'kind':kind,'steps':steps,'parameters':p.numel(),'seconds':time.monotonic()-t,'initial_loss':losses[0],'last_loss':losses[-1],'max_update':float(p.detach().abs().max())}
 with torch.no_grad():
  for name,f in [('train',tf),('validation',vf),('development',df)]:out[name]=metrics(f,logits_for(f,d,b))
 return out, (d.detach().clone() if d is not None else None,b.detach().clone() if b is not None else None)

def refine(h,a,b,passes):
 for _ in range(passes):
  h=h+0.25/passes*F.linear(torch.tanh(F.linear(h,a)),b)
 return h

def frozen_hidden(f):
 with torch.no_grad():
  g=model.layers[-1].router(f['h']).softmax(-1); m=torch.zeros_like(f['h'])
  for i in range(9):m=m+g[:,i:i+1]*f['peer'][:,i]
  return model.final_norm(f['residual']+m)

def refine_experiment(passes,steps=40):
 torch.manual_seed(61216)
 a=torch.nn.Parameter(torch.randn(8,model.d_model)*0.02)
 b=torch.nn.Parameter(torch.zeros(model.d_model,8))
 opt=torch.optim.AdamW([a,b],lr=0.001,weight_decay=0.01)
 teacher=tf['base'].softmax(-1)
 losses=[];t=time.monotonic()
 for _ in range(steps):
  opt.zero_grad(set_to_none=True)
  z=model.lm_head(refine(hidden_sets['train'],a,b,passes))
  loss=F.cross_entropy(z,tf['y'])+2*F.kl_div(z.log_softmax(-1),teacher,reduction='batchmean')
  loss.backward()
  assert all(torch.isfinite(p.grad).all() for p in (a,b))
  opt.step();losses.append(float(loss.detach()))
 assert b.detach().abs().max()>0
 report={'passes':passes,'steps':steps,'parameters':a.numel()+b.numel(),'seconds':time.monotonic()-t,'initial_loss':losses[0],'last_loss':losses[-1],'max_update_b':float(b.detach().abs().max())}
 with torch.no_grad():
  for name,f in [('train',tf),('validation',vf),('development',df)]:
   report[name]=metrics(f,model.lm_head(refine(hidden_sets[name],a,b,passes)))
 return report,(a.detach().clone(),b.detach().clone())

def advance(model,seqs,generated,done,n):
 t=time.monotonic()
 with torch.inference_mode():
  for _ in range(n):
   if all(done):break
   width=max(map(len,seqs));x=torch.full((len(seqs),width),tok.pad_token_id,dtype=torch.long)
   for i,row in enumerate(seqs):x[i,:len(row)]=torch.tensor(row)
   logits=model(x)['logits'][torch.arange(len(seqs)),torch.tensor([len(r)-1 for r in seqs])]
   assert torch.isfinite(logits).all()
   for i,k in enumerate(logits.argmax(-1).tolist()):
    if not done[i]:generated[i].append(k);seqs[i].append(k);done[i]=k in stop or len(generated[i])==64
 return time.monotonic()-t

def new_group(rows,indices):
    ss=[tok.encode(tok.render_chat([{'role':'user','content':rows[i]['prompt']}],add_generation_prompt=True)) for i in indices]
    return {'indices':indices,'seqs':ss,'generated':[[] for _ in indices],'done':[False]*len(indices)}

def evaluate_next(rows,order,results,state=None,batch_size=8,budget=18,params=None):
    started=time.monotonic()
    groups=0;tokens=0
    while time.monotonic()-started<budget and len(results)<len(rows):
        if state is None:
            inds=[i for i in order if i not in results][:batch_size]
            state=new_group(rows,inds)
        advance(model,state['seqs'],state['generated'],state['done'],1)
        if all(state['done']):
            for idx,g in zip(state['indices'],state['generated']):results[idx]=list(g)
            tokens+=sum(map(len,state['generated']))
            groups+=1;state=None
    return state,time.monotonic()-started,groups,tokens

def score_outputs(rows,outs):
 out={}
 for i,g in outs.items():
  r=rows[i];a=numeric_answer(tok.decode(g,skip_special_tokens=True));hit=a==Decimal(str(r['expected']))
  for k in ['overall',r['panel'],r['family']]:
   d=out.setdefault(k,{'n':0,'correct':0,'parsed':0});d['n']+=1;d['correct']+=int(hit);d['parsed']+=int(a is not None)
 return out

def paired_result(rows,base,candidate):
 b={i:numeric_answer(tok.decode(g,skip_special_tokens=True))==Decimal(str(rows[i]['expected'])) for i,g in base.items()}
 c={i:numeric_answer(tok.decode(g,skip_special_tokens=True))==Decimal(str(rows[i]['expected'])) for i,g in candidate.items()}
 assert set(b)==set(c)==set(range(len(rows)))
 return {'baseline':sum(b.values()),'candidate':sum(c.values()),'wins':sum(c[i] and not b[i] for i in b),'regressions':sum(b[i] and not c[i] for i in b),'identical_token_outputs':sum(base[i]==candidate[i] for i in b)}


def run(source, volume, lock, max_seconds=1800):
    global model,tok,tf,vf,df,hidden_sets,stop,numeric_answer
    from local_access import admit, MANIFEST, PANEL
    started=time.monotonic()
    admission=admit(source,volume,lock)
    if admission['status']!='VERIFIED_PRIVATE_INPUTS_ONLY':
        raise RuntimeError('Private admission failed')
    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError('CPU-only build required')
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint,PeerBlockBank
    from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint,build_panels,fresh_tasks
    from vincent.neural_fusion.vincent_native.training_and_datasets import load_verified_trading_corpus,load_pinned_validation
    from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
    from vincent.neural_fusion.build_trading_corpus import normalized
    from safetensors import safe_open
    torch.set_num_threads(4)
    checkpoint=Path(volume)/'native_sampled_recovery_v9b'
    inputs=Path(volume)/'native_unification_inputs_v2'
    manifest=verified_checkpoint(checkpoint,MANIFEST)
    train,_=load_verified_trading_corpus(inputs/'corpus')
    val,_=load_pinned_validation(inputs/'validation')
    historical,evidence=build_panels(train,val)
    assert len(historical)==176 and evidence['task_sha256']==PANEL
    dev=fresh_tasks(seed=261219,per_family=4)
    forbidden={normalized(x['prompt']) for x in historical}|{normalized(r['messages'][0]['content']) for r in train+val}
    assert len(dev)==36 and not any(normalized(r['prompt']) in forbidden for r in dev)
    assert not ({normalized(r['messages'][0]['content']) for r in train}&{normalized(r['messages'][0]['content']) for r in val})
    t=time.monotonic()
    model,tok,_=restore_expanded_checkpoint(checkpoint)
    model.eval().requires_grad_(False)
    banks=[p for _,p in model.iter_peers() if isinstance(p,PeerBlockBank)]
    assert len(model.peer_ids)==27 and sum(len(p.blocks) for p in banks)==56
    restore_seconds=time.monotonic()-t
    stop={tok.eos_token_id,tok.special_to_id['<|vincent_end|>']}
    def guard():
        if time.monotonic()-started>max_seconds:raise TimeoutError('Cooperative CPU research bound')
    def encode_dev(r):
        return tok.encode_chat([{'role':'user','content':r['prompt']},{'role':'assistant','content':'ANSWER: '+str(r['expected'])}],max_length=512)
    t=time.monotonic()
    tr=select_encoded(train,6,61216)
    va=select_encoded(val,6,61217)
    de=[encode_dev(r) for r in dev]
    assert len(tr)==len(va)==6 and all(de)
    def extract(rows,size):
        chunks=[]
        for i in range(0,len(rows),size):
            guard()
            result=capture_features(rows[i:i+size])
            assert result['delta']==0
            chunks.append(result)
        return merge_features(chunks)
    tf=extract(tr,2);vf=extract(va,2);df=extract(de,4)
    feature_seconds=time.monotonic()-t
    baseline={n:metrics(f,f['base']) for n,f in [('train',tf),('validation',vf),('development',df)]}
    static,sp=experiment('static');adaptive,ap=experiment('adaptive')
    hidden_sets={n:frozen_hidden(f) for n,f in [('train',tf),('validation',vf),('development',df)]}
    for n,f in [('train',tf),('validation',vf),('development',df)]:
        assert torch.equal(model.lm_head(hidden_sets[n]),f['base'])
    one,_=refine_experiment(1);two,_=refine_experiment(2)
    with torch.no_grad():
        g=model.layers[-1].router(df['h']).softmax(-1)
        omission=[]
        for i in range(9):
            m=torch.zeros_like(df['h'])
            for j in range(9):
                if j!=i:m=m+g[:,j:j+1]*df['peer'][:,j]
            omission.append(metrics(df,model.lm_head(model.final_norm(df['residual']+m))))
    def evaluate(rows,hook=None):
        order=sorted(range(len(rows)),key=lambda i:(len(tok.encode(tok.render_chat([{'role':'user','content':rows[i]['prompt']}],add_generation_prompt=True))),i))
        outputs={};state=None;seconds=0.
        h=None if hook is None else model.layers[-1].router.register_forward_hook(hook)
        try:
            while len(outputs)<len(rows):
                guard()
                state,dt,_,_=evaluate_next(rows,order,outputs,state,budget=16)
                seconds+=dt
        finally:
            if h is not None:h.remove()
        return outputs,seconds
    hist,ht=evaluate(historical)
    base,bt=evaluate(dev)
    adapt,at=evaluate(dev,lambda m,a,o:o+F.linear(a[0],ap[0]))
    stat,st=evaluate(dev,lambda m,a,o:o+sp[1])
    verified_checkpoint(checkpoint,MANIFEST)
    parent=model.state_dict();n=0
    for name in manifest['shard_sha256']:
        with safe_open(str(checkpoint/name),framework='pt',device='cpu') as shard:
            for key in shard.keys():
                assert torch.equal(parent[key],shard.get_tensor(key))
                n+=1
    assert n==len(parent)
    return {'historical':score_outputs(historical,hist),'development':score_outputs(dev,base),
            'adaptive_generation':paired_result(dev,base,adapt),'static_generation':paired_result(dev,base,stat),
            'conditional':{'baseline':baseline,'static':static,'adaptive':adaptive,'one_pass':one,'two_pass':two,'omission':omission},
            'parent_tensors_equal':n,'restore_seconds':restore_seconds,'feature_seconds':feature_seconds,
            'generation_seconds':{'historical':ht,'development':bt,'adaptive':at,'static':st},
            'peak_process_rss_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'elapsed_seconds':time.monotonic()-started,'optimizer_updates':160,'promotion_allowed':False}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True)
    p.add_argument('--volume',required=True)
    p.add_argument('--lock',required=True)
    p.add_argument('--max-seconds',type=int,default=1800)
    a=p.parse_args()
    print(json.dumps(run(a.source,a.volume,a.lock,a.max_seconds),indent=2))
