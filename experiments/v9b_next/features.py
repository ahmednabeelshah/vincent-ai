"""Exact, session-only frozen feature cache for repeated head experiments."""
from .common import check, digest, frozen, sha
from vincent.neural_fusion.vincent_native.training_and_datasets import _collate_batch
import hashlib
import torch
import torch.nn.functional as F

ARMS=("ce_only","ce_replay_kl","shuffled_replay_kl")

def hash_tensor(tensor):
    t=tensor.detach().contiguous()
    check(t.device.type=="cpu","CPU only")
    return digest([str(t.dtype),list(t.shape),sha(t.reshape(-1).view(torch.uint8).numpy().tobytes())])

def cache_key(model,tok,rows,identity):
    check(all(not (m._forward_hooks or m._forward_pre_hooks) for m in model.modules()),"active intervention")
    check(not torch.is_autocast_enabled("cpu"),"autocast")
    check(not any(m.training for m in model.modules()),"training layer")
    check(bool(rows) and all(len(r["input_ids"])==len(r["labels"]) for r in rows),
          "missing or incompatible rows")
    return digest(["frozen-causal-v1",identity,frozen(model),model.config,tok.sha256(),
                   [(r["input_ids"],r["labels"]) for r in rows],str(torch.__version__),
                   torch.get_num_threads(),torch.get_float32_matmul_precision(),
                   torch.are_deterministic_algorithms_enabled(),torch.backends.mkldnn.enabled])

@torch.no_grad()
def extract(model,tok,rows,hidden_only):
    """Preserve two-row order and every supervised token including chat suffix."""
    h=[]; y=[]
    for start in range(0,len(rows),2):
        ids,labels=_collate_batch(rows[start:start+2],tok.pad_token_id)
        check(ids.shape[1]<=model.max_seq_len and not (labels[:,0]!=-100).any(),"length or target shift")
        if hidden_only:
            state=model.embed(ids)
            for layer in model.layers:
                state,_,_=layer(state,omit_peer=None)
            state=model.final_norm(state)
        else:
            state=model(ids)["hidden"]
        check(state.dtype==torch.float32 and torch.isfinite(state).all().item(),"finite float32 required")
        mask=labels[:,1:]!=-100
        h.append(state[:,:-1][mask].clone())
        y.append(labels[:,1:][mask].clone())
    result=torch.cat(h),torch.cat(y)
    check(len(result[0])==len(result[1])>0,"empty feature cache")
    return result

class FrozenFeatures:
    """A single bounded entry. Every hit must match the original model, data and payload."""
    def __init__(self,limit):
        check(type(limit) is int and 0<limit<=1024**3,"explicit cache budget required")
        self.limit=limit
        self.clear()

    def clear(self):
        self.key=None
        self.tensors=()
        self.hashes=()
        self.bytes=0

    def read(self,model,tok,rows,identity):
        key=cache_key(model,tok,rows,identity)
        check(key==self.key,"stale cache key")
        check(tuple(map(hash_tensor,self.tensors))==self.hashes,"corrupt cached features")
        return tuple(t.clone() for t in self.tensors)

    def populate(self,model,tok,rows,identity):
        self.clear()
        key=cache_key(model,tok,rows,identity)
        tokens=sum(sum(y!=-100 for y in r["labels"][1:]) for r in rows)
        size=tokens*(4*model.d_model+8)
        check(4*size<=self.limit,"cache and verification copies exceed budget")
        reference=extract(model,tok,rows,False)
        candidate=extract(model,tok,rows,True)
        check(cache_key(model,tok,rows,identity)==key,"mutable source")
        self.hashes=tuple(map(hash_tensor,reference))
        check(self.hashes==tuple(map(hash_tensor,candidate)),"projection bypass mismatch")
        self.key=key
        self.tensors=candidate
        self.bytes=size
        return self.read(model,tok,rows,identity)

def schedule(fit,rep,seed=261220):
    gen=torch.Generator().manual_seed(seed)
    check(min(len(fit[1]),len(rep[1]))>=128,"insufficient token coverage")
    batches=[(torch.randint(len(fit[1]),(128,),generator=gen),
              torch.randint(len(rep[1]),(128,),generator=gen)) for _ in range(64)]
    return batches,torch.randperm(len(fit[1]),generator=gen)

def train_arm(mode,weight,fit,rep,plan,*,audit=False):
    """Same equations as the R3 CPU research loop. Only a disposable head tensor is optimized."""
    check(mode in ARMS and not weight.requires_grad and weight.device.type=="cpu"
          and weight.dtype==torch.float32,"head contract")
    batches,perm=plan
    student=torch.nn.Parameter(weight.clone())
    opt=torch.optim.AdamW([student],lr=3e-4,weight_decay=0)
    fx,fy=fit
    rx,ry=rep
    proof=hashlib.sha256()
    losses=[]
    for i,j in batches:
        x=fx[perm[i]] if mode=="shuffled_replay_kl" else fx[i]
        loss=F.cross_entropy(F.linear(x,student),fy[i])+F.cross_entropy(F.linear(rx[j],student),ry[j])
        if mode!="ce_only":
            with torch.no_grad():
                teacher=F.linear(rx[j],weight.float()).log_softmax(-1)
            loss=loss+F.kl_div(F.linear(rx[j],student).log_softmax(-1),teacher.exp(),reduction="batchmean")
        check(torch.isfinite(loss).item(),"nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        if audit:
            for t in (loss,student.grad,student,opt.state[student]["exp_avg"],opt.state[student]["exp_avg_sq"]):
                check(torch.isfinite(t).all().item(),"nonfinite trajectory")
                proof.update(hash_tensor(t).encode())
    check(len(losses)==64,"schedule drift")
    return dict(mode=mode,losses=digest(losses),weights=hash_tensor(student),
                first=losses[0],last=losses[-1],trajectory=proof.hexdigest() if audit else None),student.detach()

@torch.no_grad()
def replay_decode(model,tok,weight,qs,limit=12):
    """Independent deterministic token readback including early stop positions."""
    out=[]
    stop={tok.eos_token_id,tok.special_to_id["<|vincent_end|>"]}
    for q in qs:
        seq=tok.encode(tok.render_chat([dict(role="user",content=q)],add_generation_prompt=True))
        check(len(seq)+limit<=model.max_seq_len,"context bound")
        answers=[]
        for _ in range(limit):
            h=model(torch.tensor([seq+answers]))["hidden"]
            z=F.linear(h,weight)[0,-1]
            check(torch.isfinite(z).all().item(),"nonfinite decode")
            answers.append(int(z.argmax()))
            if answers[-1] in stop:
                break
        out.append(answers)
    return digest(out)
