"""Randomized boundary, exact bit-pattern and isolation regressions."""
import random
import unittest
from unittest.mock import patch
import torch

from .bench import fixture
from .engine import Engine, Plan
from .kernel import compiled
from .tune import choose
from dataclasses import asdict


class Properties(unittest.TestCase):
    def test_tail_lanes_and_signed_zero(self):
        with compiled() as (kernel,width,_):
            for seed in (11,13,41):
                rng = random.Random(seed)
                g = torch.Generator().manual_seed(seed)
                for cols in [1,7,8,9,15,16,17,31,32,33]+[rng.randrange(1,1025) for _ in range(8)]:
                    q = torch.randint(-128,128,(19,cols),dtype=torch.int8,generator=g)
                    s = torch.randn(19,generator=g)
                    s[:2] = torch.tensor([-0.,0.])
                    expected = (q.float()*s[:,None]).view(torch.int32)
                    for lanes in (1,8,16):
                        if lanes<=width:
                            self.assertTrue(torch.equal(expected,kernel(q,s,lanes).view(torch.int32)))
            with self.assertRaises(ValueError):
                kernel(q.T,s)

    def test_stale_frozen(self):
        m,_,rows = fixture(53,.03)
        m.eval()
        x = torch.tensor([rows[0].ids])
        with Engine(m,Plan(cache_bytes=2**24),fixture=True).session() as e,torch.no_grad():
            m(x)
            self.assertGreater(e.info['weights']['cached_bytes'],0)
            for mod in m.modules():
                if getattr(mod,'use_int8',False):
                    for name,b in mod.named_buffers(recurse=False):
                        if name.endswith('_q') and b.ndim==2:
                            b.zero_()
            with self.assertRaisesRegex(ValueError,'frozen input changed'):
                m(x)

    def test_cache_pressure(self):
        m,_,_ = fixture(59,.03)
        with patch('experiments.v9b_round8.engine._available',return_value=256):
            with Engine(m,Plan(cache_bytes=2**24),fixture=True).session() as e:
                self.assertEqual(e.info['weights']['budget'],0)

    def test_drift_or_cold_cost_disqualifies(self):
        native = dict(active=True,plan=asdict(Plan('reference')),proof='matched',cold=1.,warm=[1.,1.])
        fast = dict(native,plan=asdict(Plan(cache_bytes=2**24)),cold=10.,warm=[.2,.3])
        self.assertIs(choose([native,fast],3),native)
        self.assertIs(choose([native,fast],100),fast)
        for value in [dict(proof='drift'),dict(active=False),dict(warm=[float('nan'),.2]),
                      dict(plan=asdict(Plan('experimental')))]:
            self.assertIs(choose([native,dict(fast,**value)],100),native)

    def test_eval_profile(self):
        from .tune import evaluation_plan
        m,tok,_ = fixture(23,.03)
        opts = dict(source='b'*40,cache={},fixture=True,candidates=[Plan(wave=3)],
                    max_new_tokens=3)
        tasks = [dict(split='train',prompt='question')]
        plan,raw = evaluation_plan(m,tok,tasks,**opts)
        winner,hit = evaluation_plan(m,tok,tasks,**opts)
        self.assertTrue(m.training and hit['hit'] and plan==winner)
        self.assertEqual(raw['records'][0]['proof'],raw['records'][1]['proof'])
        with self.assertRaises(ValueError):
            evaluation_plan(m,tok,[dict(split='validation',prompt='x')],**opts)


class RuntimeIdentity(unittest.TestCase):
    def test_rotary_drift_invalidates_certificate(self):
        from .reuse import Parent
        m,tok,_ = fixture(631,.04)
        m.eval().requires_grad_(False)
        source = Parent(m,tok)
        m2,_ = source.copy()
        m2.layers[1].attn.rope_cos.zero_()
        source.verify()
        with Engine(m,fixture=True).session() as e:
            _,cert = e.generate(tok,['x'],max_new_tokens=4)
            m.layers[1].attn.rope_cos.zero_()
            with patch('experiments.v9b_round8.engine.exact_batch_greedy') as fast:
                _,changed = e.generate(tok,['x'],max_new_tokens=4,certificate=cert)
                fast.assert_not_called()
                self.assertNotEqual(cert['key'],changed['key'])
        with self.assertRaises(ValueError):
            source.copy()

    def test_tuner_rejects_rotary_drift(self):
        from .tune import evaluation_plan
        m,tok,_ = fixture(633,.04)
        data = [dict(split='train',prompt='study')]
        options = dict(source='c'*40,cache={},fixture=True,
                       candidates=[Plan(wave=3)],max_new_tokens=4)
        _,old = evaluation_plan(m,tok,data,**options)
        m.layers[2].attn.rope_sin.zero_()
        _,new = evaluation_plan(m,tok,data,**options)
        self.assertFalse(new['hit'])
        self.assertNotEqual(old['key'],new['key'])
