"""Factorial adaptive hybrid replay and length curriculum; five-digit extrapolation."""
import json, random, time, os
import torch
from torch.nn import functional as F
from experiments.systematic_generalization import NeuralColumns, encode_inputs, SEEDS
from vincent.factory.contracts import require, process_memory_stats, assert_public_cpu_isolation, stable_digest
from experiments.v9b_engine.resources import ensure

def panel(width, seed, n):
    rng=random.Random(seed)
    rows=set()
    while len(rows)<n:
        rows.add(tuple(sorted((rng.randrange(10**(width-1),10**width),rng.randrange(10**(width-1),10**width)))))
    return sorted(rows)

def tensors(rows,width,sub):
    require(2 <= width <= 5 and len(rows)>0,"bounded hybrid width")
    require(all(10**(width-1)<=a<=b<10**width for a,b in rows),"pair width/order")
    x=torch.tensor([[[int(i),int(j)] for i,j in zip(str(a)[::-1],str(b)[::-1])]+[[0,0]] for a,b in rows],dtype=torch.long)
    if sub: x=x.flip(-1)
    y=torch.tensor([[int(c) for c in str(b-a if sub else a+b).zfill(width+1)[::-1]] for a,b in rows])
    return x,y

class OperationColumns(torch.nn.Module):
    """Explicit task conditioning, with optional frozen independent pathways."""
    def __init__(self, seed, isolated):
        super().__init__()
        self.shared=NeuralColumns("recurrent",seed)
        self.operation=torch.nn.Embedding(2,32)
        self.isolated=isolated
        self.cross=torch.nn.Parameter(torch.zeros(32))
        self.router=torch.nn.Linear(32,32)
        self.mode=""
        self.second=NeuralColumns("recurrent",seed) if isolated else None

    def forward(self,x,sub=False):
        m=self.second if self.isolated and sub else self.shared
        h=m.input_proj(m.embed(x).flatten(-2))
        h=h+self.operation.weight[int(sub)]
        if sub and self.mode in ("hybrid_adaptive_cross","adaptive_replay","adaptive_long","adaptive_long_replay"):
            with torch.no_grad():
                donor=self.shared.input_proj(self.shared.embed(x).flatten(-2))
                state=self.shared.initial.expand(h.shape[0],-1)
                states=[]
                for step in donor.unbind(1):
                    state=self.shared.cell(step,state)
                    states.append(state)
                donor=torch.stack(states,dim=1)
            gate=torch.tanh(self.cross)
            if self.mode in ("hybrid_adaptive_cross","adaptive_replay","adaptive_long","adaptive_long_replay"): gate=gate*torch.sigmoid(self.router(h))
            h=h+gate*donor
        state=m.initial.expand(h.shape[0],-1)
        timeline=[]
        for step in h.unbind(1):
            state=m.cell(step,state)
            timeline.append(state)
        h=torch.stack(timeline,dim=1)
        return m.head(h+m.ff(m.norm(h)))

@torch.no_grad()
def score(m, data, sub=False):
    x,y=data
    return float(m(x,sub).argmax(-1).eq(y).all(-1).float().mean())

def run():
    ensure()
    assert_public_cpu_isolation()
    require(os.environ.get("GITHUB_ACTIONS")=="true" and torch.get_num_threads()<=2,"public CI only")
    start=time.monotonic()
    train={}
    fresh={}
    for width in (2,3,4,5):
        rows=panel(width,973921+width,1280)
        random.Random(973913+width).shuffle(rows)
        train[width]=rows[:1024]
        fresh[width]=rows[1024:]
        require(not set(train[width]) & set(fresh[width]),"overlap")
    # Preflight every supported width and both operations before training.
    for w in (2,3,4,5):
        for sub in (False,True):
            x,y=tensors(fresh[w][:2],w,sub)
            require(x.shape==(2,w+1,2) and y.shape==(2,w+1),'preflight shape')
            probe=OperationColumns(SEEDS[0],True)
            probe.mode='adaptive_long_replay'
            require(probe(x,sub).shape==(2,w+1,10),'preflight forward')
    results=[]
    for seed in SEEDS:
        for mode in ("hybrid_adaptive_cross","adaptive_replay","adaptive_long","adaptive_long_replay"):
            m=OperationColumns(seed,True)
            m.mode=mode
            opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False)
            gen=torch.Generator().manual_seed(seed+81)
            pools={(w,s):tensors(train[w],w,s) for w in (2,3,4) for s in (False,True)}
            positions=0
            for step in range(768):
                sub=step>=512
                width=2+step%2
                if mode in ("adaptive_long","adaptive_long_replay"):
                    width=2+(step%3)
                if mode in ("adaptive_replay","adaptive_long_replay") and sub and step%16 in (0,1): sub=False
                if step==512 and mode!="isolated_fresh":
                    m.second.load_state_dict(m.shared.state_dict())
                    with torch.no_grad():
                        m.operation.weight[1].copy_(m.operation.weight[0])
                x,y=pools[width,sub]
                # Match 60 supervised positions for widths 2, 3 and 4.
                idx=torch.randint(len(x),(60//(width+1),),generator=gen)
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(m(x[idx],sub).flatten(0,1),y[idx].flatten())
                require(bool(torch.isfinite(loss)),"nonfinite")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.)
                opt.step()
                positions+=y[idx].numel()
                if step==511:
                    before={str(w):score(m,tensors(fresh[w],w,False)) for w in (2,3,4,5)}
                if step%32==0:
                    require(time.monotonic()-start<240 and process_memory_stats()["peak_rss_bytes"]<2**31,"resource cap")
            require(positions==768*60,"position match")
            after={str(w):score(m,tensors(fresh[w],w,False)) for w in (2,3,4,5)}
            subtraction={str(w):score(m,tensors(fresh[w],w,True),True) for w in (2,3,4,5)}
            results.append(dict(seed=seed,arm=mode,addition_before=before,addition_after=after,subtraction=subtraction,positions=positions,parameters=sum(p.numel() for p in m.parameters())))
    print("TRANSFER_RESULT",json.dumps(dict(results=results,updates=4*4*768,positions=sum(r['positions'] for r in results),wall_seconds=time.monotonic()-start,peak_rss_bytes=process_memory_stats()["peak_rss_bytes"],panel_digest=stable_digest(fresh),actual_617m_training=False,private_acceptance=False,auto_promoted=False),sort_keys=True),flush=True)
    multitask_run()

def multitask_run():
    """Learn operation routing from symbol tokens; no arithmetic in prediction."""
    start=time.monotonic()
    records=[]
    for seed in SEEDS:
        for mode in ("shared","routed"):
            torch.manual_seed(seed)
            # Fixed-width operands and explicit operation symbol, not answer hints.
            class Net(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.emb=torch.nn.Embedding(14,24)
                    self.enc=torch.nn.GRU(24,48,batch_first=True)
                    self.route=torch.nn.Linear(48,4)
                    self.experts=torch.nn.ModuleList([torch.nn.Linear(48,48) for _ in range(4)])
                    self.head=torch.nn.Linear(48,40)
                def forward(self,x):
                    h=self.enc(self.emb(x))[1][-1]
                    weights=self.route(h).softmax(-1)
                    z=torch.stack([torch.tanh(e(h)) for e in self.experts],1)
                    if mode=="shared": weights=torch.ones_like(weights)/4
                    return self.head(h+(z*weights.unsqueeze(-1)).sum(1)).reshape(-1,4,10)
            def dataset(split):
                rng=random.Random(seed+ (9123 if split else 123))
                rows=[]
                for op in range(4):
                    pairs=[(a,b) for a in range(1,20) for b in range(1,20) if (a*23+b)%5==0 if op!=3 or a>=b]
                    if not split:
                        pairs=[(a,b) for a in range(1,20) for b in range(1,20) if (a*23+b)%5!=0 if op!=3 or a>=b]
                    rng.shuffle(pairs)
                    for a,b in pairs:
                        if op==1 and a<b: continue
                        y=(a+b,a-b,a*b,a//b)[op]
                        x=[int(c) for c in f"{a:02d}"]+[10+op]+[int(c) for c in f"{b:02d}"]
                        rows.append((x,[int(c) for c in f"{y:04d}"],op))
                return tuple(torch.tensor(t) for t in zip(*rows))
            x,y,_=dataset(False);tx,ty,ops=dataset(True)
            m=Net();opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False)
            gen=torch.Generator().manual_seed(seed)
            for step in range(512):
                idx=torch.randint(len(x),(32,),generator=gen)
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(m(x[idx]).flatten(0,1),y[idx].flatten())
                require(bool(torch.isfinite(loss)),"multitask finite")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if step%32==0: require(time.monotonic()-start<180 and process_memory_stats()["peak_rss_bytes"]<2**31,"multitask cap")
            with torch.no_grad():
                ok=m(tx).argmax(-1).eq(ty).all(-1)
                records.append(dict(seed=seed,arm=mode,accuracy=[float(ok[ops==i].float().mean()) for i in range(4)],counts=[int((ops==i).sum()) for i in range(4)]))
    print("MULTITASK_RESULT",json.dumps(dict(records=records,updates=4096,wall_seconds=time.monotonic()-start,private_acceptance=False),sort_keys=True),flush=True)
