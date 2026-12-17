"""No credentials or private initializer. Real native methods, synthetic in-memory transports."""
import io
import tempfile
from pathlib import Path
import unittest

from bridge.test_github_journal import FixtureStore
from experiments.v9b_engine.checkpoint import Journal
from experiments.v9b_engine.durable_fit import DurableJournal
from experiments.v9b_engine.workload import digest,tensors
from experiments.v9b_engine.optimizer import Adam
from .bench import fixture
from .engine import Engine,Plan
from .native import Native,view

BINDING = 'a'*64
PROTOCOL = digest(['native-control',8,13])


class Volume:
    def __init__(self):
        self.objects = {}

    def exists(self,key,name):
        return (key,name) in self.objects

    def mkdir(self,key):
        pass

    def write(self,key,name,stream):
        if self.exists(key,name):
            raise AssertionError('overwrite')
        self.objects[key,name] = stream.read()

    def read(self,key,name):
        return io.BytesIO(self.objects[key,name])


class PublicStore(FixtureStore):
    def close(self):
        pass


class Simulation(DurableJournal):
    def __init__(self,path,store,remote):
        Journal.__init__(self,path,BINDING)
        self.store,self.github = store,remote
        self.source = 'b'*40
        self.resume_pin = None
        self.remaining = 1024**3
        self.published,self.github_published = [],[]


def adapter(log):
    return Native(log,protocol=PROTOCOL,fixture=True)


class NativeTests(unittest.TestCase):
    def test_native_transport_and_continuation(self):
        store,remote = Volume(),PublicStore()
        remote.remaining = 1024**3
        m,_,rows = fixture(13,.03)
        with tempfile.TemporaryDirectory() as tmp:
            with Simulation(Path(tmp)/'source',store,remote) as journal:
                with Engine(m,fixture=True).session() as e,e.training(
                        journal=adapter(journal),expected=BINDING) as w:
                    w.update(rows[0])
                    pin = w.save()['sha256']
                    weights = tensors(m.named_parameters())
                    control = w.update(rows[1],audit=True)
                # Read new state using a stock Journal and the native paged Adam interface.
                fresh,_,_ = fixture(13,.03)
                opt = Adam(fresh,1e-5,storage='paged',scratch=tmp)
                try:
                    tr = view(fresh,opt)
                    state = Journal.restore(journal,tr)
                    self.assertEqual(state['progress']['next'],1)
                    self.assertEqual(tensors(fresh.named_parameters()),weights)
                    self.assertEqual(set(opt.count.values()),{1})
                finally:
                    opt.close()
            m,_,rows = fixture(13,.03)
            uploads = remote.uploads
            with Simulation(Path(tmp)/'fresh',store,remote) as log:
                with Engine(m,Plan(storage='paged'),fixture=True).session() as e,e.training(
                        journal=adapter(log),expected=pin,scratch=tmp) as w:
                    self.assertEqual(remote.uploads,uploads)
                    self.assertEqual(w.update(rows[1],audit=True),control)
                    w.save()
                    w.update(rows[2])
                    w.save()
                    self.assertEqual(len(log.generations()),3)
                self.assertEqual(len(remote.releases),3)
                self.assertTrue(all(r['immutable'] for r in remote.releases))
                m,_,_ = fixture(13,.03)
                with self.assertRaisesRegex(ValueError,'rollback'):
                    with Engine(m,fixture=True).session() as e,e.training(
                            journal=adapter(log),expected=pin):
                        self.fail('rolled back')

    def test_corruption_rejected_before_fallback(self):
        with tempfile.TemporaryDirectory() as root,Journal(root,BINDING) as log:
            m,_,rows = fixture(13,.03)
            with Engine(m,fixture=True).session() as e,e.training(
                    journal=adapter(log),expected=BINDING) as w:
                for row in rows[:2]:
                    w.update(row)
                    pin = w.save()['sha256']
            next(log.generations()[0].glob('*.safetensors')).write_bytes(b'broken fixture')
            m,_,_ = fixture(13,.03)
            with self.assertRaises(ValueError):
                with Engine(m,fixture=True).session() as e,e.training(
                        journal=adapter(log),expected=pin):
                    self.fail('unexpected restore')
            self.assertEqual(log.fallbacks,0)

    def test_protocol_drift(self):
        with tempfile.TemporaryDirectory() as root,Journal(root,BINDING) as log:
            m,_,rows = fixture(13,.03)
            with Engine(m,fixture=True).session() as e,e.training(
                    journal=adapter(log),expected=BINDING) as w:
                w.update(rows[0])
                pin = w.save()['sha256']
            m,_,_ = fixture(13,.03)
            other = Native(log,protocol='0'*64,fixture=True)
            with self.assertRaisesRegex(ValueError,'unbound native state'):
                with Engine(m,fixture=True).session() as e,e.training(journal=other,expected=pin):
                    self.fail('changed objective')


class Admission(unittest.TestCase):
    def test_capacity(self):
        import torch
        from .capacity import plan,limits
        from unittest.mock import patch
        from experiments.v9b_engine.resources import MIB
        m,_,_ = fixture(13,.03)
        threads = torch.get_num_threads()
        self.assertGreaterEqual(limits()['cores'],threads)
        with patch('experiments.v9b_round8.capacity.limits',return_value=dict(cores=4,headroom=511*MIB)):
            self.assertEqual(plan(m,ceiling=512*MIB,reserve=512*MIB)['cache_bytes'],0)
            with self.assertRaises(ValueError):
                plan(m,ceiling=512*MIB,reserve=512*MIB,expected_threads=threads+1)

    def test_first_pass(self):
        from .notebook import execute
        from experiments.v9b_engine.resources import MIB
        import torch
        m,tok,_ = fixture(19,.03)
        opts = dict(fixture=True,tasks=[dict(id='a',prompt='a?',expected='1')],
                    guard=lambda:None,expected_threads=torch.get_num_threads(),max_new_tokens=4)
        ref = execute(m,tok,mode='reference',**opts)
        fast = execute(m,tok,adaptive_cap=512*MIB,**opts)
        self.assertEqual(ref['score'],fast['score'])
        self.assertGreater(fast['receipt']['weights']['hits'],0)
        self.assertTrue(fast['receipt']['capacity']['full'])


class RestoreOrder(unittest.TestCase):
    def test_volume_resume_and_reject_before_publication(self):
        store = Volume()
        with tempfile.TemporaryDirectory() as tmp:
            m,_,rows = fixture(13,.03)
            with Simulation(Path(tmp)/'original',store,None) as journal:
                with Engine(m,fixture=True).session() as e,e.training(
                        journal=adapter(journal),expected=BINDING) as w:
                    w.update(rows[0])
                    pin = w.save()['sha256']
                    locator = journal.published[-1]
                    control = w.update(rows[1],audit=True)
            for valid in (False,True):
                m,_,rows = fixture(13,.03)
                with Simulation(Path(tmp)/str(valid),store,None) as log:
                    log.resume_pin = locator
                    if not valid:
                        other = Native(log,protocol='1'*64,fixture=True)
                        with self.assertRaisesRegex(ValueError,'unbound native state'):
                            with Engine(m,fixture=True).session() as e,e.training(
                                    journal=other,expected=pin):
                                self.fail('changed objective')
                        self.assertFalse(log.published)
                    else:
                        with Engine(m,fixture=True).session() as e,e.training(
                                journal=adapter(log),expected=pin) as w:
                            self.assertEqual(w.update(rows[1],audit=True),control)
                            self.assertEqual(log.published,[locator])
