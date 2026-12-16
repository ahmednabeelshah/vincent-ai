"""Local training entry points. Only call on a disposable, already admitted student."""
import time
import re
import fcntl
import os
import tempfile
from pathlib import Path
import torch

from .resources import ensure, require
from .workload import digest,tensors
from .checkpoint import Journal,identity,sha,regular
from .train import Trainer,Policy,graph
from .objective import validate


def load_student(root,manifest_sha):
    """Restore a disposable student from an independently trusted and admitted native source."""
    from experiments.v9b_r3.cpu_inference_acceleration import fast_restore
    ensure()
    root=Path(root)
    marker=root/'provenance_manifest.json'
    require(not root.is_symlink() and root.is_dir(),'invalid checkpoint root')
    regular(marker)
    require(sha(marker)==manifest_sha,'parent mismatch')
    student,tok,manifest,stats=fast_restore(root,threads=torch.get_num_threads())
    graph(student)
    require(tok.vocab_size==student.vocab_size and sha(marker)==manifest_sha,'restore drift')
    return student,tok,manifest,stats


def export_student(m,tok,destination,lineage):
    """New, standalone Vincent safetensors artifact. No optimizer state or promotion."""
    from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint
    from .checkpoint import sync
    ensure()
    graph(m)
    path=Path(destination)
    require(not path.exists() and not path.is_symlink(),'new private export path required')
    require(tok.vocab_size==m.vocab_size,'wrong tokenizer')
    path.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='.export-') as tmp:
        stage=Path(tmp)/'student'
        manifest=save_vincent_checkpoint(m,tok,stage,max_shard_bytes=24<<20,
            extra_provenance={'development_only':True,'promoted':False,'lineage':lineage})
        for member in stage.iterdir():
            regular(member)
            sync(member)
        stage.chmod(0o700)
        sync(stage)
        signature=sha(stage/'provenance_manifest.json')
        fd=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY|os.O_NOFOLLOW)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            require(not path.exists() and not path.is_symlink(),'concurrent export')
            stage.rename(path)
            os.fsync(fd)
        finally:
            os.close(fd)
    return signature,manifest


def session(m,x,y,*,policy,journal,total_steps,batch_size,tokenizer_hash,seed=410,
            interval=1,scratch=None,fault=None):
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
        with Journal(journal,binding) as log:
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
                        metadata=state,timings=timings,weights=tensors(m.named_parameters()),
                        moments=tensors(trainer.opt.items()),counts=digest(trainer.opt.count))
