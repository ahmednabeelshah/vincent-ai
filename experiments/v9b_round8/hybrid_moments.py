"""Fixed-budget hybrid paged AdamW for A/B engineering; opt-in only.

Keep original Adam.step arithmetic, tensor order, clock and audit unchanged.
Hot moments have the same SHA-256 integrity checks as paged moments.
A frozen selection is made before the first update; no mid-trajectory tuning.
"""
import hashlib
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.resources import available_memory, require

MIB=1024**2
def choose_hot(sizes, cap):
    require(type(cap) is int and 0<=cap<=512*MIB,"hot cap")
    require(all(isinstance(k,str) and type(v) is int and v>0 for k,v in sizes.items()),"moment sizes")
    chosen=[];remaining=cap
    # Deterministic, large-region-first packing. No calibration labels or timings.
    for n in sorted(sizes,key=lambda n:(-sizes[n],n)):
        if sizes[n]<=remaining:
            chosen.append(n);remaining-=sizes[n]
    return tuple(chosen),cap-remaining

def pair_hash(m,v):
    h=hashlib.sha256()
    for t in (m,v):
        h.update(memoryview(t.contiguous().numpy()).cast("B"))
    return h.digest()

class HybridAdam(Adam):
    def __init__(self,model,lr=3e-4,*,scratch,cap_bytes=0,reserve_bytes=2*1024**3):
        require(type(reserve_bytes) is int and reserve_bytes>=1024**3,"headroom reserve")
        require(type(cap_bytes) is int and 0<=cap_bytes<=512*MIB,"requested cap")
        super().__init__(model,lr,storage="paged",scratch=scratch)
        self.requested_cap=cap_bytes
        self.available_at_admission=available_memory()
        cap=min(cap_bytes,max(0,self.available_at_admission-reserve_bytes)//2)
        names,self.hot_bytes=choose_hot({n:2*p.nbytes for n,p in self.params.items()},cap)
        self.hot=frozenset(names)
        self.reserve=reserve_bytes
        self.hot_reads=0;self.hot_writes=0

    def read(self,name):
        if name not in self.hot or name not in self.count:
            return super().read(name)
        m,v=self.moments[name]
        require(pair_hash(m,v)==self.hashes[name],"resident moment integrity")
        self.hot_reads+=1
        return m,v

    def write(self,name,step,m,v):
        if name not in self.hot:
            return super().write(name,step,m,v)
        require(m.is_contiguous() and v.is_contiguous(),"resident moment layout")
        if name not in self.moments:
            # Capacity is checked again before each first residency. A failure
            # poisons a disposable step; caller must discard, never retry it.
            require(available_memory()>=self.reserve,"resident moment headroom")
        self.moments[name]=(m,v)
        self.hashes[name]=pair_hash(m,v)
        self.count[name]=step
        self.hot_writes+=1
        require(self.resident<=self.hot_bytes,"resident moment cap")

    def report(self):
        return dict(requested_cap=self.requested_cap,admitted_hot_bytes=self.hot_bytes,
                    resident_bytes=self.resident,hot_tensors=len(self.hot),
                    hot_reads=self.hot_reads,hot_writes=self.hot_writes,
                    available_at_admission=self.available_at_admission)
