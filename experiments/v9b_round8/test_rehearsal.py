from unittest import TestCase
from unittest.mock import patch
from experiments.v9b_engine.workload import digest
from experiments.v9b_round6.lineage import _rng
from .rehearsal import isolated
from .qualification import qualify
from .bench import fixture
from .reuse import Parent


class Rehearsal(TestCase):
    def test_scope_and_objects(self):
        with self.assertRaises(ValueError),isolated(fixture=False):
            self.fail('public access')
        with isolated(fixture=True) as (path,store,open_log):
            with self.assertRaises(ValueError):
                store.read('1'*64,'../COMPLETE')
            with self.assertRaises(ValueError):
                store.read('..','COMPLETE')
        self.assertFalse(path.exists())

    def test_injected_mismatch(self):
        import torch
        from .engine import Student
        original = Student.update
        def drift(w,*args,**kwargs):
            trace = original(w,*args,**kwargs)
            if w.engine.plan.storage=='paged':
                trace['weights'] = 'wrong'
            return trace
        info = {}
        state = digest(_rng())
        with patch.object(Student,'update',drift),self.assertRaisesRegex(ValueError,'training drift'):
            qualify(lambda:fixture(723,.03)[:2],digest('fault'),lambda:None,info,fixture=True)
        self.assertEqual(info['mismatch_step'],1)
        self.assertEqual(info['mismatch_fields'],['weights'])
        self.assertFalse(info['matched'])
        self.assertEqual(state,digest(_rng()))

    def test_clone(self):
        import torch
        m,tok,_ = fixture(621,.04)
        parent = Parent(m,tok)
        fresh,_ = parent.copy()
        with torch.no_grad():
            next(fresh.parameters()).add_(1)
        parent.verify()
        with torch.no_grad():
            next(m.parameters()).add_(1)
        with self.assertRaises(ValueError):
            parent.copy()


def smoke(emit):
    from time import perf_counter
    from experiments.v9b_engine.resources import memory,require
    import gc
    seed = 819
    scale = .18
    def build():
        return fixture(seed,scale)[:2]
    report = {}
    t = perf_counter()
    parent = Parent(*build())
    setup = perf_counter()-t
    state = digest(_rng())
    qualify(parent.copy,digest(['rehearsal',seed]),lambda:None,report,fixture=True)
    parent.verify()
    require(report['matched'] and report['steps_completed']==7 and report['cache_active']
            and digest(_rng())==state,'incomplete qualification')
    emit('rehearsal',seed=seed,scale=scale,setup_s=setup,total_s=perf_counter()-t,**report,**memory())
    # Same fresh input and verified identity for all loaders. Alternate timing order.
    from .reuse import identity
    from .profile import summary
    loads = [[],[]]
    for arm in (0,1,1,0,0,1):
        gc.collect()
        t = perf_counter()
        if arm:
            m,tok = parent.copy()
        else:
            m,tok = build()
            require(identity(m,tok)==parent.pin,'rebuild drift')
        loads[arm].append(perf_counter()-t)
        del m,tok
    parent.verify()
    emit('setup',rebuild=summary(loads[0]),copy=summary(loads[1]),samples=loads)
