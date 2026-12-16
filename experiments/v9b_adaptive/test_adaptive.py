"""Offline tests. Never read private artifacts. Run once inside the pinned CPU environment."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import torch
import torch.nn.functional as F
from experiments.v9b_learn import native, replication_check
from experiments.v9b_learn.binding import checkpoint, restore
from experiments.v9b_learn.compare import bits
from experiments.v9b_next.common import catalog
from . import analysis, audit, cooperate, feedback, fusion, measure, mixed, refine, worlds

HERE = Path(__file__).parent
RESULTS = HERE/'results'
PAD = native.TOK.pad_token_id


class Mechanisms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        cls.m = native.fixture(401).eval()
        cls.rows = worlds.panel('base',0)[:4]+worlds.panel('train',0)[:4]
        cls.x,cls.y = native.batch(cls.rows)

    def test_inventory(self):
        c = catalog()
        self.assertEqual((c['peers'],c['blocks'],c['datasets']),(27,56,29))
        self.assertEqual(sum(len(b.blocks) for _,b in self.m.iter_peers()),56)
        self.assertEqual(sum(p.numel() for p in self.m.parameters()),151147)

    def test_dense_equals_vincent(self):
        expected = self.m(self.x,labels=self.y)
        actual = fusion.run(self.m,self.x,PAD,y=self.y)
        self.assertTrue(torch.equal(expected['logits'],actual['logits']))
        torch.testing.assert_close(actual['ce'],expected['ce_loss'])

    def test_padding_independent(self):
        v = audit.padding(native.fixture(709),self.rows)
        self.assertLess(v['repaired_delta'],1e-5)
        self.assertGreater(v['native_delta'],.01)

    def test_padding_zero_credit(self):
        z = torch.randn(3,7,5,requires_grad=True)
        valid = torch.arange(7)[None,:]<torch.tensor([1,3,5])[:,None]
        loss = fusion.balance(z,valid)
        loss.backward()
        self.assertEqual(z.grad[~valid].abs().max().item(),0.)
        self.assertGreater(float(z.grad[valid].norm()),0.)

    def test_reject_left_padding_and_displaced_target(self):
        bad = self.x.clone()
        bad[:,1]=PAD
        for x,y in [(bad,self.y),(self.x,self.y.roll(1,1)),(self.x,torch.full_like(self.y,-100))]:
            with self.assertRaises(ValueError):
                fusion.run(self.m,x,PAD,y=y)

    def test_native_omission(self):
        x = self.x
        masked = fusion.run(self.m,x,PAD,fusion.Route(omit=(9,)))
        ref = self.m(x,omit_peer=self.m.peer_ids[9])
        self.assertTrue(torch.equal(masked['logits'],ref['logits']))

    def test_balanced_gates_and_future_invariance(self):
        cfg = fusion.Route(adaptive=1.)
        a = fusion.run(self.m,self.x,PAD,cfg)
        b = fusion.run(self.m,self.x[:,:8],PAD,cfg)
        for p,q in zip(a['gates'],b['gates']):
            torch.testing.assert_close(p[:,:8],q)
            torch.testing.assert_close(p.sum(-1),torch.ones_like(p[...,0]))
            self.assertGreaterEqual(p.min().item(),.1/9-1e-7)

    def test_sparse_execution(self):
        with self.assertRaises(ValueError):
            fusion.run(self.m,self.x,PAD,fusion.Route(sparse=3))
        with torch.inference_mode():
            a = fusion.run(self.m,self.x,PAD)
            b = fusion.run(self.m,self.x,PAD,fusion.Route(sparse=9))
            c = fusion.run(self.m,self.x,PAD,fusion.Route(sparse=3))
            torch.testing.assert_close(a['logits'],b['logits'])
            self.assertEqual(3*c['work'],a['work'])

    def test_projection(self):
        p = torch.nn.Parameter(torch.tensor([1.,2.]))
        g = cooperate.reduce_conflict(-2*p[0]+p[1],p[0],[p],True)
        self.assertLess(g[0],0)
        self.assertAlmostEqual(g[-1],0.)
        torch.testing.assert_close(p.grad,torch.ones_like(p))

    def test_matching_exposure(self):
        a,b = (torch.tensor([cooperate.coefficients(k,i) for i in range(320)]).sum(0)
               for k in ('joint','staged'))
        torch.testing.assert_close(a,b)

    def test_nonadditive_utility(self):
        rows = worlds.panel('train',0)[:8]
        x,y = native.batch(rows)
        out = fusion.run(self.m,x[:,:11],PAD)
        parts = torch.stack([v[:,-1] for v in out['parts']],1)
        _,_,joint,_,u,v = cooperate.utility(self.m,out['states'][-1][:,-1],parts,y[:,11])
        alt = fusion.run(self.m,x[:,:11],PAD,fusion.Route(omit=(18+int(u[0]),18+int(v[0]))))
        def lp(o):
            return o['logits'][:,-1].log_softmax(-1)[torch.arange(len(rows)),y[:,11]]
        torch.testing.assert_close(joint[:,0],lp(out)-lp(alt),atol=5e-6,rtol=1e-4)

    def test_teacher_selection_and_no_teacher_gradient(self):
        teacher = torch.zeros(3,4,6,requires_grad=True)
        student = torch.randn_like(teacher,requires_grad=True)
        y = torch.tensor([[-100,0,0,-100],[-100,0,1,-100],[-100,0,0,-100]])
        replay = torch.tensor([True,True,False])
        loss,agree,_ = fusion.supervision(student,teacher,y,replay,'selective')
        loss.backward()
        self.assertEqual(agree.tolist(),[True,False,True])
        self.assertIsNone(teacher.grad)
        self.assertTrue(torch.count_nonzero(student.grad[1:])==0)
        self.assertTrue(torch.count_nonzero(student.grad[0])>0)

    def test_unseen_targets_denied(self):
        for name in ('old','double','joint','single','deep'):
            rows = worlds.panel(name,0)[:4]
            with self.assertRaises(ValueError):
                feedback.targets(*native.batch(rows),rows)

    def test_recurrent_prefix_consistency(self):
        for arm in ('native','off','focus','flat'):
            cfg = feedback.config(arm)
            a = feedback.recurrent(self.m,self.x,PAD,cfg)
            b = feedback.recurrent(self.m,self.x[:,:9],PAD,cfg)
            torch.testing.assert_close(a['logits'][:,:9],b['logits'],atol=2e-5,rtol=2e-5)

    def test_recurrent_batch_invariance(self):
        cfg = feedback.config('native')
        a = feedback.recurrent(self.m,self.x,PAD,cfg)
        b = feedback.recurrent(self.m,self.x[-1:],PAD,cfg)
        torch.testing.assert_close(a['logits'][-1:],b['logits'],atol=2e-5,rtol=2e-5)

    def test_perturbation_removed_on_error(self):
        branch = self.m.layers[-1].moe_norm
        before = len(branch._forward_hooks)
        handle,_ = refine.perturb(self.m,'drop',torch.tensor([True]),None)
        try:
            with self.assertRaises(ValueError):
                feedback.targets(self.x,self.y,worlds.panel('old',0)[:8])
        finally:
            handle.remove()
        self.assertEqual(len(branch._forward_hooks),before)

    def test_checkpoint_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            dest = Path(temp)/'scratch.pt'
            receipt = checkpoint(dest,self.m,'safe')
            with self.assertRaises(ValueError):
                restore(dest,self.m,receipt,'different')
            dest.write_bytes(dest.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                restore(dest,self.m,receipt,'safe')


class Evidence(unittest.TestCase):
    def test_no_leak(self):
        (a,x),(b,y) = [worlds.verify(f) for f in (0,1)]
        self.assertFalse(x & y)
        self.assertEqual((a['joint'][0],b['joint'][0]),(1344,4032))
        self.assertTrue(all(not {r.prompt for r in mixed.mixed(f,d)} & (x|y)
                            for f in (0,1) for d in (2,4)))

    def test_regression_not_net(self):
        a,b = [dict(mask=s,n=4) for s in ('1000','0111')]
        self.assertEqual(measure.lost(a,b),1)
        with self.assertRaises(ValueError):
            measure.lost(a,dict(mask='011',n=3))

    def test_prior_fresh_replication(self):
        root = HERE.parent/'v9b_learn/results/repeat'
        r = replication_check.compare(root)
        self.assertEqual(json.loads(json.dumps(r)),analysis.read(root,'replication'))
        self.assertTrue(r['replicated'])

    def test_previous_causal_control(self):
        root = HERE.parent/'v9b_learn/results/repeat'
        for s in (307,311,313):
            item = analysis.read(root,f'repeat-{s}')['cross']['intervention']
            self.assertEqual(item['self'],item['earlier'])
            self.assertEqual(item['swap']['donor'],288)

    def test_incomplete_grades_denied(self):
        with self.assertRaises(ValueError):
            bits(dict(n=4,mask='110',correct=2,pairs=1))
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                analysis.analyze(Path(temp))

    def test_replay_aggregate(self):
        actual = json.loads(json.dumps(analysis.analyze(RESULTS)))
        self.assertEqual(actual,analysis.read(RESULTS,'summary'))
        self.assertFalse(actual['native_improvement'] or actual['promotion'])
        for f in range(2):
            compare = actual['contrasts']
            self.assertTrue(compare[f'feedback_matched_{f}']['screen_pass'])
            self.assertTrue(compare[f'feedback_matched_{f}']['causal_cut'])
            self.assertFalse(compare[f'router_matched_{f}']['screen_pass'])
            self.assertFalse(compare[f'decorrelation_{f}']['screen_pass'])
        for k in ('3','6','8'):
            self.assertGreater(actual['timing'][k]['lost_total'],0)

    def test_native_receipt_scope(self):
        d = analysis.read(RESULTS,'native_summary')
        self.assertEqual(d['parent_manifest'],catalog()['parent'])
        self.assertEqual(d['optimizer_steps'],0)
        self.assertFalse(d['promotion_allowed'])
        self.assertEqual(d['evidence']['historical']['overall']['correct'],12)
        self.assertEqual(d['evidence']['development']['overall']['correct'],1)
