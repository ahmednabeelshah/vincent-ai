"""Dedicated, deterministic CPU worker. No dispatch, network or data discovery."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, asdict
from decimal import Decimal
import threading
import time
import torch

from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.remat import replace
from experiments.v9b_engine.resources import require, memory, MIB
from experiments.v9b_engine.train import graph, _EXCLUSIVE
from experiments.v9b_engine.workload import digest, tensors
from experiments.v9b_r3.cpu_inference_acceleration import exact_batch_greedy, _numba_dequant
from experiments.v9b_round5.learning import objective, ARMS
from experiments.v9b_round5.scope import require_fixture_scope
from experiments.v9b_round6.lineage import _rng
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy, numeric_answer
from .profile import Timeline, hardware
from .reuse import identity as runtime_identity


@dataclass(frozen=True)
class Plan:
    mode: str = 'exact'
    kernel: str = 'torch'
    cache_bytes: int = 0
    storage: str = 'ram'
    wave: int = 8
    min_elements: int = 0
    moment_bytes: int = 0

    def __post_init__(self):
        require(self.mode in ('reference','exact','experimental')
                and self.kernel in ('torch','numba','cpp','direct')
                and self.storage in ('ram','paged','eager','hybrid')
                and type(self.wave) is int and 1 <= self.wave <= 32
                and type(self.cache_bytes) is int and 0 <= self.cache_bytes <= 2048*MIB
                and type(self.min_elements) is int and self.min_elements >= 0, 'invalid plan')
        if self.mode == 'reference':
            require(self.kernel == 'torch' and not self.cache_bytes and self.storage == 'ram',
                    'native reference has no overrides')
        require(type(self.moment_bytes) is int and (
            (self.storage=='hybrid' and self.mode=='experimental' and 0<self.moment_bytes<=512*MIB)
            or (self.storage!='hybrid' and self.moment_bytes==0)), 'experimental moment cap')
        if self.storage=='eager':
            require(self.mode=='experimental','early gradient release is a study only')


def compatible():
    h = hardware()
    require(torch.version.cuda is None and torch.version.hip is None
            and torch.are_deterministic_algorithms_enabled()
            and not torch.is_autocast_enabled('cpu')
            and 1 <= h['threads'] <= min(h['cores'],4) and h['interop'] == 1
            and torch.get_float32_matmul_precision() == 'highest', 'CPU FP32 admission')
    return h


def _direct(q,s):
    """FP32 row scaling in one dispatch, with independent storage for autograd."""
    return torch.mul(q,s[:,None])


def _available(h):
    room = h['available_bytes']
    if h['address_limit'] > 0:
        room = min(room, h['address_limit'] - memory()['virtual'])
    return max(0, room)


@contextmanager
def weights(model, plan, report, reserve):
    """Read-only native getter cache. Validate each accelerated frozen pair once.

    Keep the native getter for other ranks, dtype requests and untrusted layouts.
    Never reuse output buffers that may still be referenced by autograd.
    """
    import os
    stats = dict(backend='torch', hits=0, cached_bytes=0, verified=0,
                 accelerated_calls=0, fallback=[])
    report['weights'] = stats
    if plan.mode == 'reference' or (plan.kernel == 'torch' and not plan.cache_bytes):
        yield
        return
    with ExitStack() as stack:
        start = time.perf_counter()
        kernel = None
        try:
            if plan.kernel == 'direct':
                kernel = _direct
            if plan.kernel == 'cpp':
                from .kernel import compiled
                kernel, stats['lanes'], stats['compile_s'] = stack.enter_context(compiled())
            if plan.kernel == 'numba':
                import numba
                require(os.getenv('NUMBA_THREADING_LAYER') == numba.config.THREADING_LAYER == 'workqueue'
                        and numba.get_num_threads() == torch.get_num_threads(), 'thread budget')
                kernel = _numba_dequant()
            if kernel:
                stats['backend'] = plan.kernel
        except Exception as exc:
            stats['fallback'].append(type(exc).__name__)
        limit = min(plan.cache_bytes, max(0, _available(hardware())-reserve))
        stats['budget'] = limit
        owner = threading.get_ident()
        known, cache, refused = {}, {}, set()

        def wrap(mod, original):
            def get(name, dtype):
                require(threading.get_ident() == owner, 'concurrent getter')
                q = getattr(mod, name+'_q', None)
                s = getattr(mod, name+'_scale', None)
                if not (dtype == torch.float32 and q is not None and s is not None
                        and q.ndim == 2 and q.dtype == torch.int8 and s.dtype == torch.float32
                        and s.shape == (q.shape[0],) and q.is_contiguous() and s.is_contiguous()
                        and not s.requires_grad and q.device.type == s.device.type == 'cpu'
                        and not q.is_inference() and not s.is_inference()):
                    return original(name, dtype)
                key = id(mod), name
                stamp = id(q), q._version, id(s), s._version
                if key in known:
                    require(known[key] == stamp, 'frozen input changed, discard session')
                if key in cache and cache[key].is_inference() and not torch.is_inference_mode_enabled():
                    stats['cached_bytes'] -= cache.pop(key).nbytes
                if key in cache:
                    stats['hits'] += 1
                    return cache[key]
                value = None
                if kernel and key not in refused and q.numel() >= plan.min_elements:
                    try:
                        value = kernel(q,s)
                        if key not in known:
                            expected = original(name,dtype)
                            require(torch.equal(value.view(torch.int32),expected.view(torch.int32)),
                                    'dequant drift')
                            stats['verified'] += 1
                        stats['accelerated_calls'] += 1
                    except Exception as exc:
                        refused.add(key)
                        stats['fallback'].append(type(exc).__name__)
                        value = None
                if value is None:
                    value = original(name,dtype)
                known[key] = stamp
                if stats['cached_bytes'] + value.nbytes <= limit:
                    cache[key] = value
                    stats['cached_bytes'] += value.nbytes
                return value
            return get

        for mod in model.modules():
            if getattr(mod,'use_int8',False):
                for key in ('_get','_get_weight'):
                    old = getattr(mod,key,None)
                    if callable(old):
                        stack.enter_context(replace(mod,key,wrap(mod,old)))
        stats['install_s'] = time.perf_counter()-start
        yield


class Engine:
    """Owns one native graph in an externally admitted, single-purpose worker."""
    def __init__(self, model, plan=Plan(), *, fixture=False, reserve=3072*MIB):
        require_fixture_scope(fixture)
        self.clock = Timeline()
        self.host = compatible()
        graph(model)
        self.model, self.plan = model, plan
        self.reserve = max(512*MIB if fixture else 3072*MIB, reserve)
        self.info = dict(plan=asdict(plan), fixture=fixture, host=self.host,
                         promotion_allowed=False, steps=0, generations=[])
        self.ready = False
        self.failed = False

    @contextmanager
    def session(self):
        require(not self.failed and not self.ready and _EXCLUSIVE.acquire(False), 'busy or failed')
        try:
            self.owner = threading.get_ident()
            with weights(self.model,self.plan,self.info,self.reserve):
                self.ready = True
                yield self
        except BaseException:
            self.failed = True
            raise
        finally:
            self.ready = False
            _EXCLUSIVE.release()

    def check(self):
        require(self.ready and not self.failed and self.owner == threading.get_ident()
                and not torch.is_autocast_enabled('cpu')
                and torch.get_num_threads() == self.host['threads']
                and torch.are_deterministic_algorithms_enabled(), 'stale CPU session')

    def receipt(self):
        return dict(self.info, failed=self.failed, performance=self.clock.report())

    @contextmanager
    def training(self, *, lr=1e-5, scratch=None, journal=None, expected=None):
        self.check()
        require(0 < lr < 1 and all(p.requires_grad for p in self.model.parameters()),
                'dense training')
        if journal is not None:
            from .native import Native
            require((self.plan.storage=="ram" or isinstance(journal,Native))
                    and expected is not None and journal.fixture==self.info["fixture"],
                    "pinned compatible journal required")
        self.model.train()
        self.model.zero_grad(set_to_none=True)
        with self.clock.span('optimizer_init'):
            if self.plan.storage == 'eager':
                opt = Adam(self.model,lr,storage='ram')
            elif self.plan.storage=='hybrid':
                from .hybrid_moments import HybridAdam
                from .capacity import limits
                require(scratch is not None,'private scratch required')
                admitted = min(self.plan.moment_bytes,max(0,limits()['headroom']-self.reserve)//2)
                opt = HybridAdam(self.model,lr,scratch=scratch,cap_bytes=admitted,
                                 reserve_bytes=max(1024*MIB,self.reserve))
            elif self.plan.storage == 'paged':
                require(scratch is not None, 'private scratch required')
                opt = Adam(self.model,lr,storage='paged',scratch=scratch)
            else:
                opt = torch.optim.AdamW(self.model.parameters(),lr=lr,weight_decay=.01,
                                        foreach=False,fused=False)
        try:
            worker = Student(self,opt,journal)
            if journal is not None:
                with self.clock.span('restore'):
                    head = journal.restore(self.model,opt,expected_sha256=expected)
                    if head:
                        worker.step = head['step']
                        worker.progress = head['progress']
                        require(worker.progress['next'] == worker.step, 'progress mismatch')
            yield worker
        finally:
            if isinstance(opt,Adam):
                if self.plan.storage=='hybrid':
                    self.info['moments'] = opt.report()
                opt.close()

    @torch.no_grad()
    def generate(self, tok, prompts, *, batch_size=3, max_new_tokens=64,
                 guard=None, certificate=None, compare=False):
        """A margin guard alone is not a proof. Bind a native token digest to the entire panel."""
        self.check()
        prompts = list(prompts)
        require(prompts and all(type(p) is str for p in prompts), 'empty or invalid panel')
        self.model.eval()
        options = dict(batch_size=batch_size,max_new_tokens=max_new_tokens,progress_check=guard)
        stats = dict(cases=len(prompts), path='reference', limit=max_new_tokens, batch=batch_size)
        self.info['generations'].append(stats)
        with self.clock.span('panel_identity'):
            key = digest([runtime_identity(self.model,tok),prompts,
                          batch_size,max_new_tokens,self.host['torch'],self.host['threads'],
                          self.host['model'],self.host['capability']])
        expected = None
        valid = (isinstance(certificate,dict) and certificate.get('key') == key
                 and certificate.get('origin') == 'reference' and certificate.get('tokens_text'))
        def native():
            with self.clock.span('reference_decode'):
                return batch_greedy(self.model,tok,prompts,**options)
        if self.plan.mode == 'reference' or compare or (self.plan.mode == 'exact' and not valid):
            expected = native()
            certificate = dict(key=key,origin='reference',tokens_text=digest(expected))
            if self.plan.mode == 'reference' or not compare:
                return expected, certificate
        detail = {}
        # User cancellation / deadline exceptions must propagate, never trigger retry.
        interrupted = False
        def progress():
            nonlocal interrupted
            if guard:
                interrupted = True
                guard()
                interrupted = False
        options['progress_check'] = progress
        try:
            with self.clock.span('incremental_decode'):
                out = exact_batch_greedy(self.model,tok,prompts,decode_rows=self.plan.wave,
                                         prefill_rows=min(8,self.plan.wave),report=detail,**options)
            stats.update(path=detail['mode'],fallback_tokens=detail.get('fallback_count',0),
                         kv_bytes=detail.get('kv_cache_bytes',0),waves=detail.get('waves',0))
            if self.plan.mode == 'exact' or compare:
                require(digest(out) == certificate['tokens_text'], 'token/text drift')
                stats['verified'] = True
            else:
                stats['verified'] = False
                certificate = None
            return out, certificate
        except (ValueError,NotImplementedError,RuntimeError,MemoryError) as exc:
            if interrupted:
                raise
            stats.update(path='reference_fallback',reason=type(exc).__name__,verified=False)
        result = expected if expected is not None else native()
        return result, dict(key=key,origin='reference',tokens_text=digest(result))

    def evaluate(self,tok,tasks,**kwargs):
        require(len(set(t['id'] for t in tasks)) == len(tasks) > 0, 'task identity')
        out, cert = self.generate(tok,[t['prompt'] for t in tasks],**kwargs)
        with self.clock.span('grade'):
            bits = [numeric_answer(a['generated_text']) == Decimal(t['expected'])
                    for t,a in zip(tasks,out,strict=True)]
        return dict(outputs=out,bits=bits,correct=sum(bits),certificate=cert)


class Student:
    def __init__(self, engine, opt, journal):
        self.engine, self.opt, self.journal = engine, opt, journal
        self.model, self.clock = engine.model, engine.clock
        self.params = dict(self.model.named_parameters())
        self.step = 0
        self.progress = dict(next=0, order=digest([]))

    def update(self,row,*,audit=False):
        e = self.engine
        e.check()
        require(row.split == 'train' and torch.is_grad_enabled() and self.model.training,
                'training split and grad mode required')
        e.failed = True  # Never retry a partial update.
        m, opt = self.model,self.opt
        m.zero_grad(set_to_none=True)
        from .capacity import limits
        require(e.host['threads'] <= limits()['cores'],'CPU allocation changed')
        with self.clock.span('forward'):
            loss,_ = objective(m,row,ARMS['control'],self.step+row.phase,
                               () if e.plan.mode=='experimental' and getattr(e,'_uncut',False) else (0,1,2),
                               reference=not (e.plan.mode=='experimental' and getattr(e,'_uncut',False)))
            require(torch.isfinite(loss), 'nonfinite objective')
        with self.clock.span('backward'):
            loss.backward()
        require(all(p.grad is not None for p in self.params.values()),'disconnected gradient')
        def grads():
            return tensors((n,p.grad) for n,p in self.params.items())
        raw = grads() if audit else None
        with self.clock.span('clip'):
            norm = torch.nn.utils.clip_grad_norm_(list(self.params.values()),1.,foreach=False,
                                                  error_if_nonfinite=True)
        clipped = grads() if audit else None
        paged = isinstance(opt, Adam)
        with self.clock.span('optimizer'):
            if paged:
                opt.step(list(self.params))
            else:
                opt.step()
        m.zero_grad(set_to_none=True)
        self.step += 1
        e.info['steps'] += 1
        self.progress = dict(next=self.step, order=digest([self.progress['order'],asdict(row)]))
        result = dict(loss=float(loss.detach()),norm=float(norm),step=self.step)
        if audit:
            def state(n,p):
                if paged:
                    return (*opt.read(n),opt.count[n])
                s = opt.state[p]
                return s['exp_avg'],s['exp_avg_sq'],int(s['step'])
            def moments():
                for n,p in self.params.items():
                    a,b,i = state(n,p)
                    require(i == self.step,'optimizer clock')
                    yield 'mean.'+n,a
                    yield 'variance.'+n,b
            result.update(raw=raw,clipped=clipped,weights=tensors(m.named_parameters()),
                          frozen=tensors(m.named_buffers()),rng=digest(_rng()),
                          moments=tensors(moments()),order=self.progress['order'],
                          scalars=tensors([('loss',loss.detach()),('norm',norm)]))
        e.failed = False
        return result

    def save(self):
        self.engine.check()
        require(self.journal is not None,'no Lineage bound')
        with self.clock.span('checkpoint'):
            return self.journal.save(self.model,self.opt,self.step,self.progress)
