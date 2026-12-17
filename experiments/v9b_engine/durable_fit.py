"""Opt-in native durable training session. Existing local fit identity stays unchanged."""
from .fit import ensure, require, digest, tensors, Journal, identity, Trainer, validate
from .checkpoint import GEN
from bridge import checkpoint_custody as custody
from bridge.github_journal import GitHubStore
import time
import re
import torch

class DurableJournal(Journal):
    """Private volume publication after every locally verified committed generation.

    The caller must supply independent free-only capacity admission for this run.
    No credentials, provider or production settings are changed by this adapter.
    """
    def __init__(self,path,binding,source,admission,*,resume=None,github_admission=None,secret_reader=None):
        custody.private_scope()
        require(custody.COMMIT.fullmatch(source or ""),"exact reviewed source required")
        require(admission.get("volume")==custody.VOLUME
                and admission.get("zero_incremental_cost_verified") is True
                and admission.get("provider_hard_no_paid_verified") is True
                and type(admission.get("remaining_bytes")) is int
                and admission["remaining_bytes"]>0
                and isinstance(admission.get("evidence"),str)
                and len(admission["evidence"].strip())>=12,"private volume admission required")
        super().__init__(path,binding)
        self.source=source
        self.store=custody.VolumeStore()
        self.remaining=admission["remaining_bytes"]
        self.resume_pin=resume
        self.published=[]
        self.github_published=[]
        self.github=None
        if github_admission is not None:
            require(callable(secret_reader),'Databricks secret reader required')
            self.github=GitHubStore(binding,source,github_admission,secret_reader)

    def __exit__(self,*args):
        try:
            return super().__exit__(*args)
        finally:
            if self.github is not None:
                self.github.close()

    def restore(self,tr):
        remote=None
        if self.github is not None:
            remote=self.github.latest()
            if self.resume_pin is None and not self.generations() and remote is not None:
                self.github.restore_latest(self,tr)
        if self.resume_pin is not None:
            require(not self.generations(),"ambiguous local and durable resume")
            name,checkpoint_id=self.resume_pin
            require(GEN.fullmatch(name) and custody.HEX.fullmatch(checkpoint_id),"invalid resume pins")
            doc=custody.verify(self.store,checkpoint_id)
            require(doc["kind"]=="journal" and doc["source"]==self.source
                    and doc["step"]==int(GEN.fullmatch(name)[1]),"durable lineage mismatch")
            # Native Journal verification checks binding, tensor schema, counts, step,
            # checksum and metadata before normal strict state/optimizer/RNG reload.
            target=self.path/name
            custody.restore(self.store,checkpoint_id,target)
            self.verify(tr,target)
            self.resume_pin=None
        result=super().restore(tr)
        if remote is not None:
            require(tr.completed>=remote[0],'refusing rollback behind GitHub checkpoint')
        if tr.completed:
            # Require durable readback before advancing after an interruption.
            generation=next(p for p in self.generations() if p not in self.failed and int(GEN.fullmatch(p.name)[1])==tr.completed)
            self._publish(tr,generation)
        return result

    def save(self,tr,metadata,*,fault=None):
        # Bound the whole candidate by trainable parameters, moments and metadata
        # before the local save; the actual exact shard bytes are checked below.
        bound=3*sum(p.nbytes for p in tr.params.values())+16*1024**2
        require(bound<=self.remaining,"durable capacity exhausted")
        generation=super().save(tr,metadata,fault=fault)
        self._publish(tr,generation)
        return generation

    def _publish(self,tr,generation):
        self.verify(tr,generation)
        doc=custody.journal_manifest(generation,self.source)
        size=sum(f["size"] for f in doc["files"])+len(custody.encoded(doc))
        require(size<=self.remaining,"durable capacity exhausted")
        checkpoint_id=custody.publish(self.store,generation,doc)
        require(custody.verify(self.store,checkpoint_id)==doc,"durable readback mismatch")
        self.remaining-=size
        self.published.append((generation.name,checkpoint_id))
        if self.github is not None:
            github_id=self.github.publish(generation,doc)
            require(github_id==checkpoint_id,'backup identity mismatch')
            self.github_published.append((generation.name,github_id))

def session(m,x,y,*,policy,journal,total_steps,batch_size,tokenizer_hash,source,admission,resume=None,seed=410,
            interval=1,scratch=None,fault=None,github_admission=None,secret_reader=None):
    """Train to an absolute update count using a cyclic sequence of seeded permutations.

    x,y are *already authorized training data*, with native unshifted assistant labels.
    Use fixed-width buckets. Never pass a validation or historical score panel.
    """
    ensure()
    require(all(type(n) is int for n in (interval,total_steps,batch_size)) and total_steps>0 and interval>0 and 0<batch_size<=len(x) and
            len(x)%batch_size==0 and type(seed) is int,'whole batches and positive counts required')
    require(isinstance(tokenizer_hash,str) and re.fullmatch('[a-f0-9]{64}',tokenizer_hash),'tokenizer digest')
    validate(m,x,y)
    data_hash=digest([tensors([('tokens',x),('labels',y)]),batch_size])
    torch.manual_seed(seed)
    timings=[]
    with Trainer(m,policy,scratch) as trainer:
        binding=identity(trainer,data_hash,seed,tokenizer_hash)
        buffers=tensors(m.named_buffers())
        with DurableJournal(journal,binding,source,admission,resume=resume,github_admission=github_admission,secret_reader=secret_reader) as log:
            start=time.perf_counter()
            state=log.restore(trainer)
            load=time.perf_counter()-start
            resumed=trainer.completed
            require(resumed<=total_steps,'refusing to rewind')
            if state is None:
                size=trainer.plan(batch_size,x.shape[1])
                state={'micro':size,'chain':binding,'last_loss':None}
            require(1<=state['micro']<=batch_size,'invalid saved plan')
            epoch=None
            while trainer.completed<total_steps:
                e,position=divmod(trainer.completed,len(x)//batch_size)
                if epoch!=e:
                    epoch=e
                    rng=torch.Generator().manual_seed(seed+e)
                    order=torch.randperm(len(x),generator=rng).view(-1,batch_size)
                rows=order[position]
                record=trainer.update(x[rows],y[rows],micro=state['micro'])
                state['chain']=digest([state['chain'],rows.tolist(),record['loss'],record['norm']])
                state['last_loss']=record['loss']
                if trainer.completed%interval==0 or trainer.completed==total_steps:
                    start=time.perf_counter()
                    require(buffers==tensors(m.named_buffers()),'refusing to publish mutated buffers')
                    log.save(trainer,state,fault=fault)
                    record['checkpoint']=time.perf_counter()-start
                timings.append(record)
            return dict(completed=trainer.completed,resumed=resumed,identity=binding,
                        recovered_older_generations=log.fallbacks,restore_seconds=load,
                        metadata=state,timings=timings,durable_generations=log.published,weights=tensors(m.named_parameters()),
                        moments=tensors(trainer.opt.items()),counts=digest(trainer.opt.count),
                        github_generations=log.github_published)
