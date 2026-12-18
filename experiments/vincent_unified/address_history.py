"""Public synthetic dynamic-memory comparison. No actual Vincent weights.

All arms see every event in order. Same initialization, train rows, labels,
updates, recurrent cell calls and trainable parameter inventory. Attention
work and stored state differ; wall time and modeled costs are reported.
"""
import hashlib
import json
import random
import resource
import sys
import time

if __name__ == "__main__":
    from experiments.v9b_engine.resources import enter
    ADMISSION = enter(threads=2)

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("full_recurrent", "keyed_attention", "anchored", "dual", "dual_history")
SEEDS = (8111, 8537, 9049)
TASKS = ("pair", "overwrite", "order", "conflict", "compose")
UPDATES, BATCH, WIDTH, SLOTS = 600, 32, 48, 8
KEYS = 8
BOS = 8

def answer(events, query):
    task, a, b = query
    first, last, index = {}, {}, {}
    for i, (k, v) in enumerate(events):
        first.setdefault(k, v)
        last[k], index[k] = v, i
    x = last[a]
    if task == 0: return (x, last[b])
    if task == 1: return (first[a], x)
    if task == 2: return (x, int(index[a] > index[b]))
    if task == 3: return (x, int(x == last[b]))
    if task == 4: return (x, last[x])
    raise ValueError(task)

def example(rng, length, burst=False, task=None):
    keys = list(range(KEYS))
    rng.shuffle(keys)
    events = [(k, rng.randrange(KEYS)) for k in keys]
    for _ in range(length-KEYS):
        k = events[-1][0] if burst and rng.random() < .65 else rng.randrange(KEYS)
        events.append((k, rng.randrange(KEYS)))
    a, b = rng.sample(keys, 2)
    query = (rng.randrange(len(TASKS)) if task is None else task, a, b)
    return tuple(events), query, answer(events, query)

def signature(row):
    return (row[0], row[1])

def dataset():
    r = random.Random(721371)
    train = [[example(r, 16 if i % 2 == 0 else 20) for _ in range(BATCH)]
             for i in range(UPDATES)]
    seen = {signature(row) for batch in train for row in batch}
    panels = {}
    for j, (name, length, burst) in enumerate(
        (("iid20",20,False),("depth32",32,False),("depth40",40,False),("burst40",40,True))):
        r = random.Random(7412831+j)
        rows = []
        for task in range(len(TASKS)):
            while sum(row[1][0] == task for row in rows) < 64:
                row = example(r, length, burst, task)
                if signature(row) not in seen:
                    seen.add(signature(row)); rows.append(row)
        panels[name] = rows
    # Change one historical event, not the query or answer supplied to model.
    # Each pair changes the oracle target by construction. No intervention
    # occurs during ordinary decoding; both histories are decoded independently.
    pairs = []
    r = random.Random(8419937)
    for task in range(len(TASKS)):
        count = 0
        while count < 64:
            row = example(r, 32, True, task)
            events, q, y = row
            edited = list(events)
            i = r.randrange(len(events))
            k,v = edited[i]
            if task == 2:
                j = r.randrange(len(events))
                edited[i], edited[j] = edited[j], edited[i]
            else:
                edited[i] = (k, (v+r.randrange(1,KEYS)) % KEYS)
            alt = (tuple(edited), q, answer(edited,q))
            if alt[2] == y or signature(row) in seen or signature(alt) in seen:
                continue
            seen.update((signature(row), signature(alt)))
            pairs.append((row,alt)); count += 1
    return train, panels, pairs

def tensorize(rows):
    e,q,y = zip(*rows)
    return torch.tensor(e),torch.tensor(q),torch.tensor(y)

class Memory(nn.Module):
    def __init__(self, d=WIDTH):
        super().__init__()
        self.d = d
        self.key = nn.Embedding(KEYS,d)
        self.value = nn.Embedding(KEYS+1,d)
        self.task = nn.Embedding(len(TASKS),d)
        self.position = nn.Linear(2,d)
        self.event = nn.Linear(3*d,d)
        self.query = nn.Linear(4*d,d)
        self.cell = nn.GRUCell(d,d)
        self.read_key = nn.Linear(d,d,bias=False)
        self.read_query = nn.Linear(d,d,bias=False)
        self.slots = nn.Parameter(torch.randn(SLOTS,d)*.02)
        self.head = nn.Sequential(nn.Linear(2*d,d),nn.GELU(),nn.Linear(d,KEYS))

    def read(self, q, mem):
        score = torch.einsum("bd,bsd->bs",self.read_query(q),self.read_key(mem)) / self.d**.5
        return torch.einsum("bs,bsd->bd",score.softmax(-1),mem)

    def encode(self, events, arm):
        b,t,_ = events.shape
        p = torch.arange(t,device=events.device,dtype=torch.float32)
        pos = self.position(torch.stack((p/20, torch.log1p(p)/3),-1))
        xs = torch.tanh(self.event(torch.cat((self.key(events[:,:,0]),self.value(events[:,:,1]),pos.expand(b,-1,-1)),-1)))
        initial = self.slots.unsqueeze(0).expand(b,-1,-1)
        state = initial.mean(1)
        slots = initial
        history = []
        # Addresses use observed event key embeddings only, not labels,
        # query identity, timestamps from outside the prefix, or oracle state.
        # Shared projection produces stable learned content-addresses.
        anchors = self.key.weight.unsqueeze(0).expand(b,-1,-1)
        address = F.normalize(self.read_key(anchors),dim=-1)
        slow = initial
        occupancy = torch.zeros(b,SLOTS,1,device=events.device)
        for i,x in enumerate(xs.unbind(1)):
            if arm in ("anchored","dual","dual_history"):
                k = self.key(events[:,i,0])
                route = F.normalize(self.read_key(k),dim=-1)
                score = 12*torch.einsum("bd,bsd->bs",route,address)
                write = score.softmax(-1).unsqueeze(-1)
                prev = (write*slots).sum(1)
                candidate = self.cell(x,prev)
                if arm in ("dual","dual_history"):
                    # A second, slow trace preserves early evidence, while
                    # fast state overwrites. Occupancy is differentiable,
                    # label independent and per sequence.
                    first_write = write*(1-occupancy)
                    slow = slow + first_write*(candidate.unsqueeze(1)-slow)
                    occupancy = occupancy + first_write
                slots = slots + write*(candidate.unsqueeze(1)-slots)
                if arm == "dual_history": history.append(candidate+k)
            elif arm == "keyed_attention":
                state = self.cell(x,initial.mean(1))
                history.append(state+self.key(events[:,i,0]))
            elif arm == "gated":
                # Learned soft routing, one GRU call per event, selective
                # replacement and retention; no oracle key-based addressing.
                score = torch.einsum("bd,bsd->bs",self.read_query(x),self.read_key(slots))/self.d**.5
                write = score.softmax(-1).unsqueeze(-1)
                prev = (write*slots).sum(1)
                candidate = self.cell(x,prev)
                slots = slots + write*(candidate.unsqueeze(1)-slots)
            else:
                state = self.cell(x, initial.mean(1) if arm == "attention" else state)
                if arm in ("attention","full_recurrent"): history.append(state)
                elif arm == "persistent" and not history: history.append(state)
        if arm == "gated": return slots
        if arm == "anchored": return slots + anchors
        if arm in ("dual","dual_history"):
            traces = torch.cat((slots+anchors+initial,slow+anchors-initial),1)
            if arm == "dual_history": return torch.cat((traces,torch.stack(history,1)),1)
            return traces
        if arm == "keyed_attention": return torch.cat((initial,torch.stack(history,1)),1)
        if arm in ("attention","full_recurrent"): return torch.cat((initial,torch.stack(history,1)),1)
        if arm == "persistent": return torch.cat((initial,history[0].unsqueeze(1),state.unsqueeze(1)),1)
        return torch.cat((initial,state.unsqueeze(1)),1)

    def decode(self, mem, query, previous):
        task,a,b = query.unbind(1)
        q = torch.tanh(self.query(torch.cat((self.task(task),self.key(a),self.key(b),self.value(previous)),-1)))
        return self.head(torch.cat((q,self.read(q,mem)),-1))

    def forward(self, e,q,y,arm):
        mem = self.encode(e,arm)
        z0 = self.decode(mem,q,torch.full_like(y[:,0],BOS))
        z1 = self.decode(mem,q,y[:,0])
        return torch.stack((z0,z1),1)

    @torch.no_grad()
    def generate(self,e,q,arm):
        mem = self.encode(e,arm)
        z0 = self.decode(mem,q,torch.full_like(q[:,0],BOS)).argmax(-1)
        z1 = self.decode(mem,q,z0).argmax(-1)
        return torch.stack((z0,z1),1)

class ExactZeroResidual(torch.autograd.Function):
    """Retain parent bit pattern at zero, while allowing readout gradients."""
    @staticmethod
    def forward(ctx, parent, delta):
        return torch.where(delta == 0, parent, parent+delta)
    @staticmethod
    def backward(ctx, grad):
        return grad, grad

class ShadowResidual(nn.Module):
    """Native-shaped isolated candidate, NOT wired into V9B.
    Caller owns per-sequence memory and optimizer/checkpoint namespace.
    """
    def __init__(self, parent_width, read_width):
        super().__init__()
        self.projection = nn.Linear(read_width,parent_width,bias=False)
        nn.init.zeros_(self.projection.weight)
    def forward(self,parent,read,enabled=False):
        if not enabled: return parent
        return ExactZeroResidual.apply(parent,self.projection(read))

def adapter_contract():
    m = ShadowResidual(8,4)
    p = torch.randn(2,8); p[0,0] = -0.0
    x = torch.randn(2,4)
    assert m(p,x,False) is p
    z = m(p,x,True)
    assert torch.equal(z.view(torch.int32),p.view(torch.int32))
    z.sum().backward()
    assert m.projection.weight.grad.abs().sum().item() > 0
    before = p.clone()
    torch.optim.SGD(m.parameters(),lr=.01).step()
    assert not torch.equal(m(p,x,True),p)
    assert torch.equal(before.view(torch.int32),p.view(torch.int32))
    clone = ShadowResidual(8,4)
    clone.load_state_dict(m.state_dict(),strict=True)
    assert torch.equal(clone(p,x,True),m(p,x,True))
    assert clone(p,x,False) is p

def fingerprint(model):
    h = hashlib.sha256()
    for name,p in model.state_dict().items():
        h.update(name.encode()); h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def predictions(model,rows,arm):
    allp = []
    for i in range(0,len(rows),64):
        e,q,y = tensorize(rows[i:i+64])
        allp.extend(model.generate(e,q,arm).tolist())
    return allp

def score(rows,pred):
    out = {task:{"n":0,"exact":0,"first":0,"second_given_first":0} for task in TASKS}
    for row,p in zip(rows,pred,strict=True):
        y = row[2]; c = out[TASKS[row[1][0]]]
        c["n"] += 1
        c["first"] += int(p[0]==y[0])
        c["exact"] += int(tuple(p)==y)
        c["second_given_first"] += int(p[0]==y[0] and p[1]==y[1])
    return out

def trial(seed,arm,train,panels,pairs):
    torch.manual_seed(seed)
    m = Memory()
    initial = fingerprint(m)
    opt = torch.optim.AdamW(m.parameters(),lr=.003)
    start = time.perf_counter()
    losses = []
    for batch in train:
        e,q,y = tensorize(batch)
        opt.zero_grad(set_to_none=True)
        z = m(e,q,y,arm)
        loss = F.cross_entropy(z.flatten(0,1),y.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        losses.append(loss.item())
    train_s = time.perf_counter()-start
    m.eval(); start = time.perf_counter()
    results = {k:score(rows,predictions(m,rows,arm)) for k,rows in panels.items()}
    flat = [row for pair in pairs for row in pair]
    pred = predictions(m,flat,arm)
    counter = {task:{"n":0,"both":0,"changed":0,"correct_original":0} for task in TASKS}
    for i,(a,b) in enumerate(pairs):
        p,q = pred[2*i:2*i+2]
        c = counter[TASKS[a[1][0]]]
        c["n"] += 1; c["changed"] += int(p!=q)
        c["correct_original"] += int(tuple(p)==a[2])
        c["both"] += int(tuple(p)==a[2] and tuple(q)==b[2])
    eval_s = time.perf_counter()-start
    return dict(seed=seed,arm=arm,initial=initial,parameters=sum(p.numel() for p in m.parameters()),
                updates=len(train),examples=sum(len(b) for b in train),
                events=sum(len(row[0]) for b in train for row in b),
                supervised_tokens=sum(2*len(b) for b in train),
                cell_calls_per_example="one_per_event",loss_first=sum(losses[:20])/20,
                loss_last=sum(losses[-20:])/20,train_s=train_s,eval_s=eval_s,
                max_rss_process_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                stored_read_slots_at_40={"full_recurrent":48,"keyed_attention":48,"anchored":8,"dual":16,"dual_history":56}[arm],
                extra_write_attention=arm in ("anchored","dual","dual_history"),scores=results,counterfactual=counter)

def main():
    seed=int(sys.argv[1]); arm=sys.argv[2]
    assert seed in SEEDS and arm in ARMS
    print("U_MATCHKEY_ADMISSION",json.dumps(ADMISSION),flush=True)
    torch.set_num_threads(2)
    adapter_contract()
    train,panels,pairs=dataset()
    print("U_MATCHKEY_DATA",hashlib.sha256(json.dumps([train,panels,pairs],sort_keys=True).encode()).hexdigest(),flush=True)
    print("U_MATCHKEY",json.dumps(trial(seed,arm,train,panels,pairs),sort_keys=True),flush=True)

if __name__=="__main__": main()
