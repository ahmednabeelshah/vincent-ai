"""Segmented native Journal adapter for wide FP32 parameters.

Uses original Journal's atomic commit, verification, fallback and RNG format.
Each wide logical tensor maps to bounded flat views; its actual optimizer clock
is NOT split. No provider access, no change to v1 custody capacity/limits, no
private publication. The separate custody gate must run before any use there.
"""
import hashlib
import torch
from experiments.v9b_engine.workload import digest
from experiments.vincent_b.block_adam import read_chunk,write_chunk
from experiments.vincent_b.stream import check,view


class SegmentedOptimizer:
    storage="paged"
    def __init__(self,opt,parts):
        self.opt=opt; self.parts=parts
        self.reading={};self.writing={}

    @property
    def count(self):
        return {name:self.opt.count[orig] for name,(orig,_,_) in self.parts.items()
                if orig in self.opt.count}

    def _sequence(self,table,orig,offset,clock):
        if orig not in table:
            check(offset==0,"segment sequence start")
            table[orig]=[0,clock,hashlib.sha256(),hashlib.sha256()]
        state=table[orig]
        check(state[0]==offset and state[1]==clock,"segment sequence/clock")
        return state

    def _finish(self,table,orig,state,n):
        state[0]+=n
        if state[0]==self.opt.params[orig].numel():
            del table[orig]
            return state[2].hexdigest(),state[3].hexdigest()
        return None

    def read(self,name):
        orig,off,n=self.parts[name]
        clock=self.opt.count[orig]
        state=self._sequence(self.reading,orig,off,clock)
        p=self.opt.params[orig]
        base=self.opt.offset[orig]+4*off
        pair=(read_chunk(self.opt.file,base,n),read_chunk(self.opt.file,base+p.nbytes,n))
        for h,t in zip(state[2:],pair):
            h.update(view(t))
        hashes=self._finish(self.reading,orig,state,n)
        if hashes is not None:
            check(hashes==self.opt.hashes[orig],"segmented moment integrity")
        return pair

    def write(self,name,clock,m,v):
        orig,off,n=self.parts[name]
        check(orig not in self.opt.count and type(clock) is int and clock>0,
              "clean logical moment restore")
        check(tuple(m.shape)==tuple(v.shape)==(n,) and m.dtype==v.dtype==torch.float32
            and torch.isfinite(m).all() and torch.isfinite(v).all() and (v>=0).all(),
            "invalid segmented moment")
        state=self._sequence(self.writing,orig,off,clock)
        base=self.opt.offset[orig]+4*off
        for i,t in enumerate((m,v)):
            state[2+i].update(view(t))
            write_chunk(self.opt.file,base+i*self.opt.params[orig].nbytes,t)
        hashes=self._finish(self.writing,orig,state,n)
        if hashes is not None:
            self.opt.hashes[orig]=hashes
            self.opt.count[orig]=clock


class SegmentedTrainer:
    def __init__(self,trainer,segment_elements=1<<20):
        check(trainer.ready and not trainer.bad and type(segment_elements) is int
              and 256<=segment_elements<=1<<20,"segmented trainer contract")
        self.trainer=trainer
        self.segment_elements=segment_elements
        self.parts={};self.params={};self.by_tensor={}
        for orig,p in trainer.params.items():
            names=[]
            for i,off in enumerate(range(0,p.numel(),segment_elements)):
                name=f"{orig}.__segment_{i:06d}"
                n=min(segment_elements,p.numel()-off)
                check(name not in self.parts,"segment name collision")
                self.parts[name]=(orig,off,n)
                self.params[name]=p.detach().view(-1)[off:off+n]
                names.append(name)
            self.by_tensor[orig]=tuple(names)
        self.groups=tuple(tuple(name for orig in group for name in self.by_tensor[orig])
                          for group in trainer.groups)
        self.policy=trainer.policy
        self.opt=SegmentedOptimizer(trainer.opt,self.parts)

    @property
    def ready(self):
        return self.trainer.ready

    @property
    def bad(self):
        return self.trainer.bad

    @bad.setter
    def bad(self,value):
        self.trainer.bad=value

    @property
    def completed(self):
        return self.trainer.completed

    @completed.setter
    def completed(self,value):
        check(not self.opt.writing,"incomplete logical moment")
        self.trainer.completed=value

    def binding(self,original_binding):
        return digest(dict(schema="native-segmented-journal-v1",parent_binding=original_binding,
                           segment_elements=self.segment_elements,logical_inventory=list(self.by_tensor)))

    def save(self,journal,metadata,**kwargs):
        check(not self.opt.reading and not self.opt.writing,"segment transfer busy")
        try:
            result=journal.save(self,metadata,**kwargs)
            check(not self.opt.reading,"incomplete logical read")
            return result
        finally:
            self.opt.reading.clear()

    def restore(self,journal):
        check(not self.completed and not self.opt.count and not self.opt.writing,"fresh logical graph")
        result=journal.restore(self)
        check(not self.opt.writing,"incomplete restore")
        return result
