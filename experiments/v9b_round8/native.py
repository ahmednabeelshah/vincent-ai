"""Round 8 full, single-row FP32 control in the unchanged native Journal file format.

The caller supplies the original admitted DurableJournal under its active lease.
Old metadata can be inspected with native tooling. Only the bound Round 8
progress schema can authorize continuation of this particular objective.
"""
from types import SimpleNamespace
import torch

from bridge import checkpoint_custody as custody
from experiments.v9b_engine.checkpoint import Journal,GEN
from experiments.v9b_engine.durable_fit import DurableJournal
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.resources import require
from experiments.v9b_engine.workload import tensors,digest
from experiments.v9b_round5.scope import require_fixture_scope
from experiments.v9b_round6.lineage import _rng,_restore_rng


class Moments:
    """Zero-copy view of the native AdamW moments, with per-parameter clocks."""
    storage = 'ram'

    def __init__(self,params,opt):
        require(type(opt) is torch.optim.AdamW and len(opt.param_groups)==1,'AdamW group')
        g = opt.param_groups[0]
        require([id(p) for p in g['params']]==[id(p) for p in params.values()]
                and g['foreach'] is False and g['fused'] is False and not g['amsgrad']
                and not g['maximize'] and g['betas']==(.9,.999) and g['eps']==1e-8
                and g['weight_decay']==.01 and g['lr']==1e-5,'native optimizer contract')
        self.params,self.opt = params,opt
        self.count = {}
        for name,p in params.items():
            if p in opt.state:
                state = opt.state[p]
                step = state['step']
                require(step.dtype==torch.float32 and step.shape==() and 0<step.item()<=2**24
                        and step.item()==int(step),'invalid clock')
                self.count[name] = int(step)

    def read(self,name):
        state = self.opt.state[self.params[name]]
        return state['exp_avg'],state['exp_avg_sq']

    def write(self,name,step,m,v):
        require(0<step<=2**24 and torch.isfinite(m).all() and torch.isfinite(v).all()
                and (v>=0).all(),'invalid native state')
        self.opt.state[self.params[name]] = dict(step=torch.tensor(float(step),dtype=torch.float32),
                                               exp_avg=m,exp_avg_sq=v)
        self.count[name] = step


def view(model,opt,step=0):
    params = dict(model.named_parameters())
    if isinstance(opt,Adam):
        require(opt.storage in ('ram','paged') and opt.lr==1e-5 and
                list(opt.params)==list(params) and all(opt.params[n] is p for n,p in params.items()),
                'native optimizer mismatch')
    else:
        opt = Moments(params,opt)
    return SimpleNamespace(m=model,opt=opt,params=params,groups=[list(params)],
                           policy=SimpleNamespace(schedule='full'),ready=True,bad=False,completed=step)


class Native:
    def __init__(self,journal,*,protocol,fixture=False):
        require_fixture_scope(fixture)
        require(isinstance(journal,Journal) and journal.lock is not None and
                (fixture or isinstance(journal,DurableJournal)),'open native journal required')
        require(custody.HEX.fullmatch(protocol),'reviewed protocol digest required')
        self.log,self.protocol,self.fixture = journal,protocol,fixture
        # Native rolling retention is unsuitable for an append-only research history.
        self.log.keep = 10**12
        self.bound = None
        self.pin = None

    def _identity(self,path):
        if isinstance(self.log,DurableJournal):
            return custody.validate(custody.journal_manifest(path,self.log.source))
        return (path/'COMPLETE').read_text()

    def _check(self,tr,expected):
        log = self.log
        rows = log.generations()
        require(len({GEN.fullmatch(p.name)[1] for p in rows})==len(rows),'local fork')
        if rows:
            log.verify(tr,rows[0])
            require(self._identity(rows[0])==expected,'local rollback or fork')
        if isinstance(log,DurableJournal):
            if log.resume_pin is not None:
                require(not rows and log.resume_pin[1]==expected,'volume pin mismatch')
            remote = log.github.latest() if log.github is not None else None
            if remote is not None:
                require(remote[1]==expected and not remote[2]['draft'],'remote pin mismatch')
            if log.resume_pin is not None or remote is not None:
                return
        require(rows or expected==log.identity,'missing pinned generation')

    def restore(self,model,opt,*,expected_sha256):
        require(self.bound is None and custody.HEX.fullmatch(expected_sha256),'fresh pinned session')
        tr = view(model,opt)
        self.frozen = tensors(model.named_buffers())
        self.scope = digest([self.protocol,tensors(model.named_parameters()),self.frozen,
                             torch.get_num_threads(),str(torch.__version__),
                             torch.backends.cpu.get_cpu_capability(),model.config])
        self._check(tr,expected_sha256)
        # Resolve the exact pinned bytes first. DurableJournal.restore normally
        # republishes on resume. Defer that side effect until the objective,
        # parent, optimizer, clocks and RNG have passed the additional checks.
        log = self.log
        if isinstance(log,DurableJournal) and not log.generations():
            if log.resume_pin is not None:
                name,key = log.resume_pin
                match = GEN.fullmatch(name)
                require(match is not None and key==expected_sha256,'invalid volume locator')
                doc = custody.verify(log.store,key)
                require(doc['kind']=='journal' and doc['source']==log.source
                        and doc['step']==int(match[1]),'wrong volume lineage')
                custody.restore(log.store,key,log.path/name)
                log.resume_pin = None
            elif log.github is not None and expected_sha256!=log.identity:
                row = log.github.restore_latest(log,tr)
                require(row and row[1]==expected_sha256,'remote advanced during restore')
        state = Journal.restore(log,tr)
        require(self.log.fallbacks==0,'refusing older generation')
        result = None
        if tr.completed:
            require(self._identity(self.log.generations()[0])==expected_sha256
                    and state.get('schema')=='r8-control-v1' and state['scope']==self.scope
                    and state['progress']['next']==tr.completed and state['rng']['torch']==
                    torch.get_rng_state().tolist(),'unbound native state')
            for name,p in tr.params.items():
                m,v = tr.opt.read(name)
                require(torch.isfinite(p.detach()).all() and torch.isfinite(m).all()
                        and torch.isfinite(v).all() and (v>=0).all(),'invalid restored state')
            _restore_rng(state['rng'])
            if isinstance(log,DurableJournal):
                log._publish(tr,log.generations()[0])
                require(log.published[-1][1]==expected_sha256,'readback identity')
            result = dict(progress=state['progress'],step=tr.completed,sha256=expected_sha256)
        else:
            require(expected_sha256==self.log.identity and state is None,'unexpected empty restore')
        self.bound = (id(model),id(opt))
        self.pin = expected_sha256
        return result

    def save(self,model,opt,step,progress):
        require(self.bound==(id(model),id(opt)) and 0<step<=2**24 and step==progress['next']
                and tensors(model.named_buffers())==self.frozen,'state changed or unbound')
        tr = view(model,opt,step)
        self._check(tr,self.pin)
        meta = dict(schema='r8-control-v1',scope=self.scope,progress=progress,rng=_rng(),prior=self.pin)
        path = self.log.save(tr,meta)
        head = self._identity(path)
        if isinstance(self.log,DurableJournal):
            require(self.log.published[-1]==(path.name,head) and
                    (self.log.github is None or self.log.github_published[-1]==(path.name,head)),
                    'unconfirmed native publication')
        result = dict(step=step,progress=progress,sha256=head,parent_sha256=self.pin)
        self.pin = head
        return result
