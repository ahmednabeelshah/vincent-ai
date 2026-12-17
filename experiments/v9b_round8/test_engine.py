from unittest import TestCase
from unittest.mock import patch
import torch

from bridge.test_github_journal import FixtureStore
from experiments.v9b_round6.lineage import Lineage
from .bench import fixture,extend
from .engine import Plan,Engine
from .lineage import LineageStore


class Remote(LineageStore, FixtureStore):
    fixture = True
    def __init__(self,log):
        FixtureStore.__init__(self)
        self.binding = log.binding
        self.remaining = 512*1024**2


def bind(log):
    m,_,_ = fixture(13,.03)
    opt = torch.optim.AdamW(m.parameters(),lr=1e-5,foreach=False,fused=False)
    log.restore(m,opt,expected_sha256=log.parent)


class Recovery(TestCase):
    def test_resume_remote(self):
        cfg = dict(protocol='ci1')
        with Lineage.synthetic(cfg) as log:
            m,_,rows = fixture(13,.03)
            with Engine(m,fixture=True).session() as e, e.training(journal=log,expected=log.parent) as w:
                w.update(rows[0])
                head = w.save()['sha256']
                remote = Remote(log)
                original = remote.write
                def interrupt(key,name,data):
                    if name == 'manifest.json':
                        raise OSError('connection lost')
                    original(key,name,data)
                with patch.object(remote,'write',interrupt),self.assertRaises(OSError):
                    remote.sync(log,expected=head)
                uploaded = remote.uploads
                self.assertGreater(uploaded,0)
                self.assertTrue(remote.latest()[2]['draft'])
                remote.sync(log,expected=head)
                self.assertEqual(remote.uploads,uploaded+1)
                remote.sync(log,expected=head)
                self.assertEqual(remote.uploads,uploaded+1)
                w.update(rows[1])
                pin = w.save()['sha256']
                remote.sync(log,expected=pin)
                oracle = w.update(rows[2],audit=True)
        with Lineage.synthetic(cfg) as fresh:
            bind(fresh)
            with self.assertRaises(ValueError):
                remote.recover(fresh,expected=head)
            remote.recover(fresh,expected=pin)
            m,_,rows = fixture(13,.03)
            with Engine(m,fixture=True).session() as e, e.training(journal=fresh,expected=pin) as w:
                self.assertEqual(w.step,2)
                self.assertEqual(w.update(rows[2],audit=True),oracle)
                self.assertGreater(fresh.audit(),0)
        with Lineage.synthetic(cfg) as fresh:
            bind(fresh)
            asset = remote.by_release[remote.latest()[2]['id']][0]['id']
            remote.payloads[asset] = b'bad'
            with self.assertRaises(ValueError):
                remote.recover(fresh,expected=pin)
            self.assertFalse(fresh._scan()[0])
            remote.releases.append(dict(remote.releases[-1],id=12345))
            with self.assertRaises(ValueError):
                remote.entries()


class Contracts(TestCase):
    def test_boundaries(self):
        m,_,rows = fixture(17)
        with self.assertRaises(ValueError):
            Engine(m)
        with self.assertRaises(ValueError):
            Plan('reference',kernel='cpp')
        with self.assertRaises(ValueError):
            Plan(kernel='bf16')
        with Engine(m,fixture=True).session() as e, e.training() as w:
            with self.assertRaises(ValueError):
                with Engine(m,fixture=True).session():
                    self.fail('concurrent session')
            self.assertEqual(w.update(extend(rows[0],512))['step'],1)

    def test_token_fallback(self):
        m,tok,_ = fixture(13)
        with Engine(m,fixture=True).session() as e:
            args = dict(max_new_tokens=4)
            a,cert = e.generate(tok,['x','xx'],**args)
            self.assertEqual(e.info['generations'][-1]['path'],'reference')
            bad = dict(cert,tokens_text='0'*64)
            b,_ = e.generate(tok,['x','xx'],certificate=bad,**args)
            self.assertEqual(a,b)
            self.assertEqual(e.info['generations'][-1]['path'],'reference_fallback')
            e.generate(tok,['xx','x'],certificate=cert,**args)
            self.assertEqual(e.info['generations'][-1]['path'],'reference')
            def stop():
                raise RuntimeError('deadline')
            with self.assertRaisesRegex(RuntimeError,'deadline'):
                e.generate(tok,['x','xx'],certificate=cert,guard=stop,**args)

    def test_kernel_fault(self):
        m,_,rows = fixture(13)
        with patch('experiments.v9b_round8.engine._numba_dequant',
                   return_value=lambda q,s: torch.full(q.shape,float('nan'))):
            with Engine(m,Plan(kernel='numba'),fixture=True).session() as e,e.training() as w:
                w.update(rows[0])
                self.assertGreater(len(e.info['weights']['fallback']),0)
                self.assertEqual(e.info['weights']['accelerated_calls'],0)

    def test_no_retry(self):
        m,_,rows = fixture(13)
        with Engine(m,fixture=True).session() as e,e.training() as w:
            with patch.object(w.opt,'step',side_effect=RuntimeError),self.assertRaises(RuntimeError):
                w.update(rows[0])
            with self.assertRaises(ValueError):
                w.update(rows[0])


class BackgroundTests(TestCase):
    def test_background_publication(self):
        from .lineage import Mirror
        from .notebook import execute
        with Lineage.synthetic(dict(test='background')) as log:
            bind(log)
            remote = Remote(log)
            m,tok,rows = fixture(13,.03)
            with self.assertRaises(ValueError):
                Mirror(remote,log,async_io=True)
            with Mirror(remote,log,async_io=True,thread_safe_lease=True) as mirror:
                result = execute(m,tok,fixture=True,guard=lambda:None,rows=rows[:2],journal=log,
                                 expected=log.parent,mirror=mirror,save_interval=1)
                self.assertEqual(len(mirror.published),2)
                self.assertEqual(remote.latest()[1],result['checkpoint']['sha256'])

    def test_profile(self):
        from .profile import Timeline,python_trace
        clock = Timeline()
        with clock.span('sample'):
            self.assertTrue(python_trace(lambda:sum(range(100))))
        self.assertIn('voluntary_switches',clock.report()['counters'])


class Direct(TestCase):
    def test_native_fallback(self):
        from .notebook import execute
        m,tok,_ = fixture(991,.04)
        m.eval().requires_grad_(False)
        options = dict(tasks=[dict(id=1,prompt='1+1?',expected='2')],guard=lambda:None,fixture=True)
        oracle = execute(m,tok,mode='reference',**options)
        with self.assertRaises(ValueError):
            execute(m,tok,mode='reference',direct=True,**options)
        # Force every eligible matrix to fail its independent raw-bit check.
        with patch('experiments.v9b_round8.engine._direct',lambda q,s:q.float()*s[:,None]+1):
            trial = execute(m,tok,direct=True,**options)
        stats = trial['receipt']['weights']
        self.assertTrue(stats['fallback'])
        self.assertEqual(stats['accelerated_calls'],0)
        self.assertEqual(trial['score'],oracle['score'])


class Release(TestCase):
    def test_release_with_stream(self):
        from .boundary import cases
        from .stream import streaming
        with self.assertRaises(ValueError):
            Plan(storage='eager')
        for seed in (191,192):
            m,tok,_ = fixture(seed,.05)
            rows,_ = cases(tok)
            with Engine(m,Plan('reference'),fixture=True).session() as e,e.training() as w:
                control = [w.update(r,audit=True) for r in rows]
            m,_,_ = fixture(seed,.05)
            with Engine(m,Plan('experimental',storage='eager'),fixture=True).session() as e:
                with e.training() as w,streaming(e,uncut=True):
                    for r,c in zip(rows,control):
                        self.assertEqual(w.update(r,audit=True),c)
                        self.assertTrue(all(p.grad is None for p in m.parameters()))
