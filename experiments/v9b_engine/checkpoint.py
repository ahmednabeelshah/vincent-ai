"""Bounded local training snapshots, separate from immutable native parents.

Publish one immutable generation with rename after durable payload and manifest.
Readers walk committed generations newest first. Frozen buffers are referenced by
digest, never duplicated per update. Only use a dedicated, trusted, private path.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import uuid
from dataclasses import asdict

import torch
from safetensors import safe_open, SafetensorError
from safetensors.torch import save_file

from .resources import require, MIB
from .workload import digest, tensors

GEN=re.compile(r'g-([0-9]{12})-([a-f0-9]{32})')
PART=re.compile(r'part-[0-9]{4}\.safetensors')
SHARD=24*MIB


def sync(path):
    fd=os.open(path,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def regular(path,size=None):
    require(path.is_file() and not path.is_symlink() and
            (size is None or path.stat().st_size==size),'invalid checkpoint file')


def identity(trainer,data_hash,run_seed,tokenizer_hash):
    require(not trainer.completed and re.fullmatch('[a-f0-9]{64}',data_hash),'fresh model and data digest required')
    # Pin the training implementation independently from test/benchmark edits.
    pkg=Path(__file__).parent
    code={key:sha(pkg/key) for key in ('optimizer.py','objective.py','train.py','workspace.py',
          'remat.py','checkpoint.py','resources.py','workload.py','fit.py')}
    root=pkg.parents[1]
    for name in ('vincent/neural_fusion/vincent_native/architecture.py',
                 'vincent/neural_fusion/expanded_fusion.py','vincent/neural_fusion/kimi_situ_expansion.py',
                 'vincent/neural_fusion/vincent_native/alignment_and_compression.py',
                 'experiments/v9b_next/requirements.lock',
                 'experiments/v9b_r3/cpu_inference_acceleration.py'):
        code[name]=sha(root/name)
    return digest(dict(version=1,source=code,torch=str(torch.__version__),
                       threads=torch.get_num_threads(),cpu=torch.backends.cpu.get_cpu_capability(),
                       policy=asdict(trainer.policy),config=trainer.m.config,
                       parent=tensors(trainer.m.state_dict().items()),seed=run_seed,
                       data=data_hash,tokenizer=tokenizer_hash))


class Journal:
    """Exclusive single writer. Use a fresh trainer on every restore."""
    def __init__(self,path,identity,keep=2):
        self.path=Path(path)
        self.identity=identity
        self.keep=keep
        self.lock=None
        self.fallbacks=0
        self.latest=None
        self.failed=set()
        require(keep>=2 and re.fullmatch('[0-9a-f]{64}',identity),'journal contract')

    def __enter__(self):
        require(self.lock is None,'journal already open')
        self.path.mkdir(mode=0o700,parents=True,exist_ok=True)
        require(not self.path.is_symlink() and self.path.is_dir(),'unsafe journal path')
        self.lock=os.open(self.path/'.writer',os.O_RDWR|os.O_CREAT|os.O_NOFOLLOW,0o600)
        try:
            fcntl.flock(self.lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pin=self.path/'IDENTITY'
            if not pin.exists():
                require(not self.generations(),'missing run identity')
                tmp=self.path/('.new-'+uuid.uuid4().hex)
                tmp.write_text(self.identity)
                sync(tmp)
                os.replace(tmp,pin)
                sync(self.path)
            regular(pin,64)
            require(pin.read_text()==self.identity,'run identity mismatch')
            # Only our abandoned, unpublished generations. Never follow links.
            for stage in self.path.glob(f'.partial-{self.identity}-*'):
                if (not stage.is_symlink() and stage.is_dir()
                    and re.fullmatch(r'[0-9a-f]{32}',stage.name.split('-')[-1])
                    and all(p.is_file() and not p.is_symlink() and
                            (p.name in ('COMPLETE','manifest.json') or PART.fullmatch(p.name))
                            for p in stage.iterdir())):
                    shutil.rmtree(stage)
            self.failed.clear()
            self.latest=0 if not self.generations() else None
            return self
        except BaseException:
            self.__exit__(None,None,None)
            raise

    def __exit__(self,*args):
        os.close(self.lock)
        self.lock=None

    def generations(self):
        return sorted((p for p in self.path.iterdir() if GEN.fullmatch(p.name)),reverse=True)

    def save(self,tr,metadata,*,fault=None):
        require(self.lock is not None and tr.ready and not tr.bad and tr.completed>=1,
                'checkpoint must follow a completed update')
        require(all(p.grad is None for p in tr.params.values()),'cannot commit a partial step')
        step=tr.completed
        final=self.path/f'g-{step:012d}-{uuid.uuid4().hex}'
        require(self.latest is not None and self.latest<step<10**12,'restore before advancing')
        stage=self.path/f'.partial-{self.identity}-{uuid.uuid4().hex}'
        stage.mkdir(mode=0o700)
        files={}
        buf={}
        size=0
        def flush():
            nonlocal size
            if not buf:
                return
            name=f'part-{len(files):04d}.safetensors'
            path=stage/name
            save_file(buf,str(path))
            sync(path)
            files[name]=[path.stat().st_size,sha(path)]
            buf.clear()
            size=0
        try:
            def groups():
                yield {'rng':torch.random.get_rng_state()}
                for name,p in tr.params.items():
                    yield {'param.'+name:p.detach()}
                    if name in tr.opt.count and tr.opt.storage!='sgd':
                        m,v=tr.opt.read(name)
                        yield {'mean.'+name:m,'variance.'+name:v}
            for group in groups():
                if size+sum(v.nbytes for v in group.values())>SHARD:
                    flush()
                for k,v in group.items():
                    require(torch.isfinite(v).all(),'nonfinite checkpoint')
                    buf[k]=v
                    size+=v.nbytes
            flush()
            receipt=dict(identity=self.identity,step=step,count=tr.opt.count,metadata=metadata,files=files)
            manifest=stage/'manifest.json'
            manifest.write_text(json.dumps(receipt,sort_keys=True,allow_nan=False))
            sync(manifest)
            (stage/'COMPLETE').write_text(sha(manifest))
            sync(stage/'COMPLETE')
            sync(stage)
            self.verify(tr,stage,expected_step=step)
            if fault is not None:
                fault('before_publish')
            os.rename(stage,final)
            sync(self.path)
            self.latest=step
            if fault is not None:
                fault('after_publish')
            # An invalid newer generation must not evict the last usable fallback.
            candidates=[p for p in self.generations() if p not in self.failed]
            for old in candidates[self.keep:]:
                if old.is_dir() and not old.is_symlink() and self.owned(old):
                    shutil.rmtree(old)
            sync(self.path)
            return final
        finally:
            if stage.exists():
                shutil.rmtree(stage)

    def owned(self,path):
        try:
            marker=path/'manifest.json'
            regular(marker)
            require(marker.stat().st_size<=2*MIB,'manifest size')
            doc=json.loads(marker.read_text())
            return (doc['identity']==self.identity and
                    all(not p.is_symlink() and p.is_file() and
                        (p.name in ('manifest.json','COMPLETE') or PART.fullmatch(p.name))
                        for p in path.iterdir()))
        except (ValueError,TypeError,KeyError,OSError):
            return False

    def verify(self,tr,path,*,expected_step=None):
        require(path.is_dir() and not path.is_symlink(),'invalid generation directory')
        marker=path/'COMPLETE'
        mf=path/'manifest.json'
        regular(marker,64)
        regular(mf)
        require(mf.stat().st_size<=2*MIB and marker.read_text()==sha(mf),'bad manifest')
        doc=json.loads(mf.read_text())
        if expected_step is None:
            match=GEN.fullmatch(path.name)
            require(match,'invalid generation name')
            expected_step=int(match[1])
        require(doc['identity']==self.identity and type(doc['step']) is int and doc['step']==expected_step>0,
                'foreign snapshot')
        count=doc['count']
        expected={}
        for i,group in enumerate(tr.groups):
            if tr.policy.schedule=='thaw':
                n=(int(i<doc['step']) if i<2 else max(0,doc['step']-2))
            else:
                n=(doc['step']+len(tr.groups)-1-i)//len(tr.groups)
            for name in group:
                if n:
                    expected[name]=expected.get(name,0)+n
        require(expected==count and all(type(n) is int for n in count.values()),'optimizer coverage')
        spec={'rng':(list(torch.random.get_rng_state().shape),'U8')}
        for name,p in tr.params.items():
            spec['param.'+name]=(list(p.shape),'F32')
            if name in count and tr.opt.storage!='sgd':
                for prefix in ('mean.','variance.'):
                    spec[prefix+name]=(list(p.shape),'F32')
        require(set(p.name for p in path.iterdir())==set(doc['files'])|{'manifest.json','COMPLETE'},
                'unexpected journal member')
        for name,(size,expected_hash) in doc['files'].items():
            require(PART.fullmatch(name) and 0<size<128*MIB,'shard name or size')
            chunk=path/name
            regular(chunk,size)
            require(sha(chunk)==expected_hash,'shard corruption')
            with safe_open(chunk,framework='pt',device='cpu') as data:
                keys=set(data.keys())
                for key in keys:
                    part=data.get_slice(key)
                    require(spec.pop(key,None)==(part.get_shape(),part.get_dtype()),'state schema')
                    if key.startswith('mean.'):
                        require('variance.'+key[5:] in keys,'moment pair')
        require(not spec,'missing tensors')
        return doc

    @torch.no_grad()
    def restore(self,tr):
        require(self.lock is not None and tr.ready and not tr.completed and not tr.opt.count,
                'restore requires fresh engine')
        candidates=self.generations()
        if not candidates:
            return None
        for path in candidates:
            try:
                doc=self.verify(tr,path)
            except (ValueError,KeyError,TypeError,OSError,SafetensorError):
                self.fallbacks+=1
                self.failed.add(path)
                continue
            try:
                for name in doc['files']:
                    with safe_open(path/name,framework='pt',device='cpu') as data:
                        for k in data.keys():
                            if k.startswith('param.'):
                                tr.params[k[6:]].copy_(data.get_tensor(k))
                            elif k.startswith('mean.'):
                                key=k[5:]
                                tr.opt.write(key,doc['count'][key],data.get_tensor(k).clone(),
                                             data.get_tensor('variance.'+key).clone())
                            elif k=='rng':
                                torch.random.set_rng_state(data.get_tensor(k))
                if tr.opt.storage=='sgd':
                    tr.opt.count.update(doc['count'])
                tr.completed=self.latest=doc['step']
                return doc['metadata']
            except BaseException:
                tr.bad=True
                raise
        raise ValueError('no verified generation, refusing to silently restart')
