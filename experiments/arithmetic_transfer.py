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
    specialist_run()

def specialist_run():
    """Matched learned routing vs uniform and explicit specialist controls."""
    start=time.monotonic()
    records=[]
    for seed in SEEDS:
        for mode in ("uniform","learned","explicit"):
            torch.manual_seed(seed)
            class Net(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.paths=torch.nn.ModuleList([NeuralColumns("recurrent",seed+i) for i in range(4)])
                    self.symbol=torch.nn.Embedding(4,32)
                    self.router=torch.nn.Linear(32,4)
                def forward(self,x,op):
                    weights=self.router(self.symbol(op)).softmax(-1)
                    if mode=="uniform": weights=torch.ones_like(weights)/4
                    if mode=="explicit": weights=F.one_hot(op,4).float()
                    z=torch.stack([p(x) for p in self.paths],1)
                    return (z*weights[:,:,None,None]).sum(1)
            def dataset(test):
                rows=[]
                for op in range(4):
                    for a in range(1,30):
                        for b in range(1,30):
                            if op in (0,2) and a>b: continue
                            if op==1 and a<b: continue
                            if op==3 and a<b: continue
                            if ((min(a,b)*31+max(a,b))%5==0)!=test: continue
                            val=(a+b,a-b,a*b,a//b)[op]
                            x=[[int(i),int(j)] for i,j in zip(f"{a:04d}"[::-1],f"{b:04d}"[::-1])]
                            rows.append((x,[int(c) for c in f"{val:04d}"[::-1]],op))
                return tuple(torch.tensor(t) for t in zip(*rows))
            x,y,o=dataset(False);tx,ty,to=dataset(True)
            m=Net();opt=torch.optim.AdamW(m.parameters(),lr=.003,foreach=False)
            gen=torch.Generator().manual_seed(seed+19)
            pools=[torch.where(o==i)[0] for i in range(4)]
            for step in range(768):
                idx=torch.cat([p[torch.randint(len(p),(8,),generator=gen)] for p in pools])
                opt.zero_grad(set_to_none=True)
                loss=F.cross_entropy(m(x[idx],o[idx]).flatten(0,1),y[idx].flatten())
                require(bool(torch.isfinite(loss)),"finite specialist loss")
                loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
                if step%32==0: require(time.monotonic()-start<240 and process_memory_stats()["peak_rss_bytes"]<2**31,"specialist cap")
            with torch.no_grad():
                ok=m(tx,to).argmax(-1).eq(ty).all(-1)
                base=[float((ty[to==i]==torch.mode(y[o==i],dim=0).values).all(-1).float().mean()) for i in range(4)]
                records.append(dict(seed=seed,arm=mode,accuracy=[float(ok[to==i].float().mean()) for i in range(4)],baseline=base,routing=m.router(m.symbol(torch.arange(4))).softmax(-1).tolist()))
    print("SPECIALIST_RESULT",json.dumps(dict(records=records,updates=9216,wall_seconds=time.monotonic()-start,private_acceptance=False),sort_keys=True),flush=True)
