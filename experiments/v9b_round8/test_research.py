import unittest
import torch
from .bench import fixture
from .engine import Plan, Engine
from .research import Budget,adaptive,diagnostic,experimental_step,efficiency


class Research(unittest.TestCase):
    def test_adaptive_boundary(self):
        m,_,rows = fixture(31,.03)
        ids = torch.tensor([rows[0].ids])
        m.eval()
        with Engine(m,fixture=True).session() as e,self.assertRaises(ValueError):
            adaptive(e,ids,Budget())
        with Engine(m,Plan('experimental'),fixture=True).session() as e:
            logits,stats = adaptive(e,ids,Budget(k=2,min_mass=0.))
            self.assertEqual(stats['bank_rows'],6*ids.numel())
            self.assertTrue(torch.isfinite(logits).all())
            _,dense = adaptive(e,ids,Budget(k=1,min_mass=1.))
            self.assertEqual(dense['bank_rows'],27*ids.numel())
            _,early = adaptive(e,ids,Budget(min_mass=0.,min_gain=.3,exit_confidence=.00001))
            self.assertEqual((early['depth'],early['block_rows']),(1,0))

    def test_probe(self):
        m,_,rows = fixture(43,.03)
        with Engine(m,fixture=True).session() as e:
            result = diagnostic(e,rows[0],rows[1])
            self.assertEqual(len(result['effects']['banks']),27)
            self.assertEqual(len(result['effects']['blocks']),56)
            self.assertEqual(len(result['router_entropy_nats']),3)
            self.assertTrue(m.training)
            self.assertTrue(all(p.grad is None for p in m.parameters()))

    def test_replay(self):
        m,_,rows = fixture(37,.03)
        with Engine(m,Plan('experimental'),fixture=True).session() as e:
            a,b = m.layers[0].peers[:2]
            opt = torch.optim.AdamW([dict(params=[a.gains],lr=1e-5),dict(params=[b.gains],lr=2e-5)],
                                    foreach=False,fused=False)
            loss = lambda: a.gains.square().mean()+b.gains.square().mean()
            res = experimental_step(e,opt,loss,[lambda:-loss()])
            self.assertEqual(res['updated'],2)
            self.assertIsNone(efficiency(.3,.55,1,0,0,-.1)['seconds_per_correct'])

    def test_zero_gain_still_needs_gradient(self):
        m,_,rows = fixture(13,.03)
        bank = m.layers[0].peers[0]
        with torch.no_grad():
            bank.gains.zero_()
        x = torch.randn(1,5,128)
        bank(x).square().mean().backward()
        self.assertGreater(bank.gains.grad.count_nonzero().item(),0)

    def test_notebook(self):
        from .notebook import execute,bootstrap
        from experiments.v9b_round6.lineage import Lineage
        with self.assertRaises(ValueError):
            bootstrap()
        with Lineage.synthetic(dict(test='notebook')) as log:
            m,tok,rows = fixture(18,.03)
            tasks = [dict(id=1,prompt='A?',expected='1')]
            opts = dict(guard=lambda:None,fixture=True,journal=log,cache_bytes=2**24,
                        max_new_tokens=4,tasks=tasks,compare=True)
            a = execute(m,tok,rows=rows[:1],expected=log.parent,**opts)
            self.assertEqual(a['checkpoint']['step'],1)
            m,tok,rows = fixture(18,.03)
            b = execute(m,tok,rows=rows[:2],expected=a['checkpoint']['sha256'],**opts)
            self.assertEqual(b['checkpoint']['step'],2)
            self.assertEqual(len(b['score']['bits']),1)
            m,tok,rows = fixture(18,.03)
            with self.assertRaisesRegex(ValueError,'changed trajectory'):
                execute(m,tok,rows=[rows[1],rows[0],rows[2]],expected=b['checkpoint']['sha256'],**opts)
