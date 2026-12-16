import copy
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import torch
import torch.nn.functional as F
from . import native, tasks, ground, match, binding, compare, audit, skills, preserve
from vincent.neural_fusion.vincent_native.architecture import _apply_rope

class Mechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.m=native.fixture(101).eval()
        cls.rows=tasks.panel('lookup')[::43]
        cls.x,cls.y=native.batch(cls.rows)

    def test_actual_graph(self):
        self.assertEqual(sum(p.numel() for p in self.m.parameters()),151147)
        self.assertEqual(len(self.m.peer_ids),27)
        self.assertEqual(Counter(type(v).__name__ for _,b in self.m.iter_peers() for v in b.blocks),
                         {'LinearSliceBranch':40,'HeterogeneousPeerBranch':10,'SiTUBranch':6})
        self.assertTrue(all(not p.requires_grad for p in self.m.buffers()))

    def test_causal_target_and_stop(self):
        out=native.forward(self.m,self.x,self.y)
        indices=torch.tensor([9,10,11])
        ce=F.cross_entropy(out['logits'][:,indices].flatten(0,1),self.y[:,indices+1].flatten())
        torch.testing.assert_close(ce,out['ce_loss'])
        self.assertTrue(self.y[:,:10].eq(-100).all())
        self.assertTrue(self.y[:,11].eq(native.END).all())
        self.assertTrue(self.y[:,12].eq(native.TOK.eos_token_id).all())

    def test_future_tokens_inert(self):
        x=self.x.clone()
        x[:,10:]=80
        a,b=[self.m(t)['logits'] for t in (x,self.x)]
        self.assertTrue(torch.equal(a[:,:10],b[:,:10]))
        out=native.forward(self.m,self.x,self.y)
        grad=torch.autograd.grad(out['logits'][:,9].square().sum(),out['states'][0])[0]
        self.assertEqual(float(grad[:,10:].abs().max()),0.)
        self.assertTrue(float(grad[:,3].norm())>0.)

    def test_native_attention_reference(self):
        a=self.m.layers[1].attn
        x=self.m.embed(self.x)
        lat=a.kv_norm(a.kv_down(x))
        def heads(t):
            return t.reshape(len(x),x.shape[1],4,12).transpose(1,2)
        def rot(t):
            return _apply_rope(t,a.rope_cos[:,:,:13],a.rope_sin[:,:,:13])
        q,k=rot(a.q_norm(heads(a.q_proj(x)))),rot(a.k_norm(heads(a.k_up(lat))))
        w=(q@k.transpose(-1,-2))/12**.5
        w=w.masked_fill(torch.ones(13,13,dtype=torch.bool).triu(1),-torch.inf).softmax(-1)
        computed=(w@heads(a.v_up(lat))).transpose(1,2).reshape_as(x)
        torch.testing.assert_close(a(x),a.o_proj(computed),atol=2e-6,rtol=2e-5)

    def test_rope_norm_and_distance(self):
        a=self.m.layers[0].attn
        def turn(t,pos):
            return _apply_rope(t,a.rope_cos[:,:,pos],a.rope_sin[:,:,pos])
        x,y=torch.randn(1,1,12),torch.randn(1,1,12)
        torch.testing.assert_close(turn(x,8).norm(),x.norm())
        torch.testing.assert_close((turn(x,1)*turn(y,3)).sum(),(turn(x,4)*turn(y,6)).sum())

    def test_residual_identity_and_norm(self):
        layer=copy.deepcopy(self.m.layers[0])
        x=self.m.embed(self.x)
        with torch.no_grad():
            layer.attn.o_proj.weight.zero_()
            for b in layer.peers:
                b.base.branch_scale.zero_()
                b.gains.zero_()
        torch.testing.assert_close(layer(x)[0],x,atol=0,rtol=0)
        torch.testing.assert_close(layer.moe_norm(x).square().mean(-1),
                                   torch.ones_like(x[:,:,0]),rtol=1e-5,atol=1e-5)

    def test_pad_gradient_defect(self):
        diagnostic=audit.padding(self.m)
        self.assertGreater(diagnostic['native_gradient_l2'],.01)
        self.assertLess(diagnostic['fixed_gradient_l2'],1e-5)

    def test_real_mixed_length_padding(self):
        rows=list(self.rows)+list(tasks.panel('double')[:3])
        x,y=native.batch(rows)
        a=native.forward(self.m,x,y)
        b=native.forward(self.m,F.pad(x,(0,4)),F.pad(y,(0,4),value=-100))
        torch.testing.assert_close(a['corrected'],b['corrected'])
        torch.testing.assert_close(a['logits'],b['logits'][:,:x.size(1)])

    def test_empty_and_misalignment(self):
        for y in [torch.full_like(self.y,-100),self.y.roll(1,1)]:
            with self.assertRaises(ValueError):
                native.forward(self.m,self.x,y)
        with self.assertRaises(ValueError):
            native.forward(self.m,F.pad(self.x,(1,0)),F.pad(self.y,(1,0),value=-100))

    def test_hook_cleanup(self):
        with patch.object(self.m.layers[1],'forward',side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                native.forward(self.m,self.x,self.y)
        for layer in self.m.layers:
            self.assertFalse(layer._forward_hooks or layer.router._forward_hooks)

    def test_causal_alignment(self):
        x,y=native.batch(tasks.panel('double')[::1400])
        out=native.forward(self.m,x,y)
        scores=ground.address(self.m,out['states'][0])
        x[:,8:]=120
        altered=self.m.layers[0](self.m.embed(x))[0]
        self.assertTrue(torch.equal(scores,ground.address(self.m,altered)))
        self.assertEqual(scores.shape[1],8)

    def test_gradients_and_fixed_buffers(self):
        m=copy.deepcopy(self.m)
        g=audit.gradients(m)
        self.assertTrue(all(v>0 for v in g['attention']+g['routers']+[g['embedding'],g['head']]))
        self.assertEqual(len(g['bridges']),83)
        self.assertTrue(all(b['grad_in']>0 and b['grad_out']>0 for b in g['bridges']))
        self.assertTrue(all(v['future_gradient']==0 for v in g['layers']))
        self.assertTrue(all(b.grad is None for b in m.buffers()))

    def test_no_generation_reference(self):
        for row,generated in zip(self.rows,native.generate(self.m,self.rows)):
            ref=self.m.generate(native.TOK,row.prompt,max_new_tokens=2)['generated_ids']
            self.assertEqual(generated[:len(ref)],ref)

    def test_restoration(self):
        with tempfile.TemporaryDirectory() as root:
            path=Path(root)/'toy.pt'
            receipt=binding.checkpoint(path,self.m,'unit')
            m=binding.restore(path,native.fixture(32),receipt,'unit')
            self.assertEqual(native.generate(m,self.rows),native.generate(self.m,self.rows))
            with self.assertRaises(ValueError):
                binding.restore(path,m,receipt,'other')
            with self.assertRaises(ValueError):
                binding.checkpoint(path,self.m,'unit')
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(ValueError):
                binding.restore(path,m,receipt,'unit')

    def test_unauthorized_replay(self):
        with self.assertRaises(ValueError):
            skills.loss_terms(self.m,self.m,tasks.panel('single')[:24]+tasks.panel('lookup')[:8])

    def test_parameter_scope(self):
        m=copy.deepcopy(self.m)
        preserve.select(m,2)
        self.assertTrue(all(not p.requires_grad for block in m.layers[:2] for p in block.parameters()))
        self.assertTrue(all(p.requires_grad for p in m.layers[2].parameters()))
        self.assertFalse(m.embed.weight.requires_grad)

    def test_two_disjoint_folds(self):
        for f in range(2):
            self.assertEqual(len(tasks.manifest(f)),9)
            for name in ('compose','joint','deep'):
                rows=tasks.sample(name,f)
                self.assertTrue(all(a.group==b.group and a.answer!=b.answer
                                    for a,b in zip(rows[::2],rows[1::2])))
        self.assertFalse({r.ops for r in tasks.panel('compose')}&
                         {r.ops for r in tasks.panel('compose',1)})

    def test_independent_program_cases(self):
        self.assertEqual(tasks.apply('p',1),3)
        self.assertEqual(tasks.apply('q',3),2)
        self.assertEqual(tasks.apply('r',2),1)
        self.assertEqual(tasks.apply('-',0),3)
        self.assertEqual(tasks.apply('v',1),2)
        r=tasks.Row('test','finance','AB',1,2,'cd',0)
        self.assertEqual(r.prompt,'A2B0:Bcd')
        self.assertEqual(r.trace,[0,1,0])
        self.assertTrue(all(min(r.trace)>=0 and max(r.trace)<=3 for r in tasks.panel('double')))

    def test_pair_and_loss(self):
        a=dict(mask='1010',n=4,correct=2,pairs=0)
        b=dict(mask='1101',n=4,correct=3,pairs=1)
        self.assertEqual(compare.delta(a,b),dict(lost=1,gained=2,before=2,after=3))
        with self.assertRaises(ValueError):
            compare.delta(a,dict(b,pairs=2))
        with self.assertRaises(ValueError):
            compare.summarize(self.rows,{},'x',['c'],'q',['old'])
