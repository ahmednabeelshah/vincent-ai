"""Public fixtures only; no checkpoints or private benchmarks."""
import unittest

import torch
from torch import nn

from vincent.research.codex_adaptive.fusion import (
    route_banks, dispatch_banks, routing_utilization, forward_native_layer,
    fit_ridge_alignment, apply_alignment, alignment_loss,
)


class RecordingBank(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(float(scale)))
        self.calls = []

    def forward(self, x):
        self.calls.append(tuple(x.shape))
        return x * self.scale


class RoutingTests(unittest.TestCase):
    def test_disabled_exact_baseline_and_no_omission(self):
        hidden = torch.tensor([[[1.,2.],[3.,4.]]])
        logits = torch.tensor([[[0.,3.],[2.,1.]]])
        banks = [RecordingBank(2),RecordingBank(3)]
        decision = route_banks(logits, enabled=False, top_k=1)
        probs = logits.softmax(-1)
        # Native order is gate * (hidden * scale); use same operation order.
        expected = probs[...,0:1]*(hidden*banks[0].scale) + probs[...,1:2]*(hidden*banks[1].scale)
        self.assertTrue(torch.equal(decision.gates, probs))
        got = dispatch_banks(hidden, banks, decision, sparse=True, rowwise=True)
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual([b.calls for b in banks], [[(1,2,2)],[(1,2,2)]])
        freq = torch.nn.functional.one_hot(probs.argmax(-1),2).float().mean((0,1))
        self.assertTrue(torch.equal(decision.aux_loss,2*(probs.mean((0,1))*freq).sum()))

    def test_single_bank_sigmoid(self):
        z = torch.tensor([[0.],[2.]])
        decision = route_banks(z, enabled=True, top_k=1)
        self.assertTrue(torch.equal(decision.gates, z.sigmoid()))
        self.assertEqual(decision.aux_loss.item(), 0.)

    def test_confidence_and_stable_ties(self):
        z = torch.tensor([[0.,0.,0.],[10.,0.,0.]])
        one = route_banks(z, enabled=True, top_k=1)
        self.assertTrue(torch.equal(one.selected, torch.tensor([[True,False,False],[True,False,False]])))
        d = route_banks(z, enabled=True, top_k=1, confidence=.8)
        self.assertEqual(d.fallback.tolist(), [True,False])
        self.assertTrue(torch.equal(d.gates[0], z.softmax(-1)[0]))
        self.assertTrue(torch.allclose(d.gates.sum(-1),torch.ones(2)))

    def test_sparse_dense_selected_output_and_gradient(self):
        h = torch.arange(12.).reshape(4,3).requires_grad_()
        z = torch.tensor([[5.,4.,0.],[0.,4.,5.],[5.,3.,0.],[0.,2.,5.]], requires_grad=True)
        d = route_banks(z, enabled=True, top_k=2)
        banks = [RecordingBank(1),RecordingBank(2),RecordingBank(3)]
        dense = dispatch_banks(h,banks,d)
        dense_grads = torch.autograd.grad(dense.sum(), (h,z,*[b.scale for b in banks]),retain_graph=True)
        for b in banks:
            b.calls.clear()
        sparse = dispatch_banks(h,banks,d,sparse=True,rowwise=True)
        sparse_grads = torch.autograd.grad(sparse.sum(), (h,z,*[b.scale for b in banks]))
        self.assertTrue(torch.allclose(sparse,dense))
        for a,b in zip(dense_grads,sparse_grads):
            self.assertTrue(torch.allclose(a,b))
        self.assertEqual([b.calls for b in banks],[[(2,3)],[(4,3)],[(2,3)]])
        self.assertEqual(routing_utilization(d,sparse=True,rowwise=True)["executed_calls"],8)

    def test_unknown_bank_not_treated_rowwise(self):
        h = torch.ones(1,2,3)
        z = torch.tensor([[[2.,0.],[2.,0.]]])
        d = route_banks(z,enabled=True,top_k=1)
        banks = [RecordingBank(1),RecordingBank(2)]
        dispatch_banks(h,banks,d,sparse=True,rowwise=[True,False])
        self.assertEqual(banks[1].calls,[(1,2,3)])
        self.assertEqual(routing_utilization(d,sparse=True,rowwise=[True,False])["executed_calls"],4)
        banks[1].calls.clear()
        dispatch_banks(h,banks,d,sparse=True,rowwise=True)
        self.assertEqual(banks[1].calls,[])

    def test_mask_only_aux_and_padding_gradient(self):
        z = torch.randn(2,3,4,requires_grad=True)
        m = torch.ones(2,3,dtype=torch.bool)
        d1 = route_banks(z,enabled=True,top_k=2,token_mask=m)
        zp = torch.cat([z, torch.randn(2,2,4)],1)
        mp = torch.cat([m,torch.zeros(2,2,dtype=torch.bool)],1)
        d2 = route_banks(zp,enabled=True,top_k=2,token_mask=mp)
        self.assertTrue(torch.equal(d1.aux_loss,d2.aux_loss))
        self.assertTrue(torch.equal(torch.autograd.grad(d1.aux_loss,z)[0],
                                    torch.autograd.grad(d2.aux_loss,z)[0]))

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            route_banks(torch.zeros(4,2),enabled=True,top_k=0)
        with self.assertRaises(ValueError):
            route_banks(torch.tensor([[1.,float('nan')]]),enabled=True)


class NativeLayerFixture(nn.Module):
    """Original native layer control math with tiny row-independent peers."""
    def __init__(self):
        super().__init__()
        self.attn_norm = nn.Identity()
        self.attn = nn.Linear(3,3,bias=False)
        self.moe_norm = nn.Identity()
        self.router = nn.Linear(3,2,bias=False)
        self.peers = nn.ModuleList([RecordingBank(1),RecordingBank(2)])
        self.peer_ids = ("first","second")
        self.top_k = 2

    def forward(self,x,*,omit_peer=None):
        x = x + self.attn(self.attn_norm(x))
        h = self.moe_norm(x)
        p = self.router(h).softmax(-1)
        aux = 2*(p.mean((0,1)) * torch.nn.functional.one_hot(
            p.argmax(-1),2).float().mean((0,1))).sum()
        mix = torch.zeros_like(h)
        info = {}
        for i,(repo,peer) in enumerate(zip(self.peer_ids,self.peers)):
            w = p[...,i:i+1]
            info[repo] = float(w.mean().item())
            if repo != omit_peer:
                mix = mix + w * peer(h)
        return x+mix,aux,info


class NativeAdapterTests(unittest.TestCase):
    def test_delegation_and_dense_enabled_parity(self):
        torch.manual_seed(131)
        layer=NativeLayerFixture()
        x = torch.randn(2,4,3)
        ref = layer(x)
        a = forward_native_layer(layer,x,enabled=False,top_k=1,sparse=True)
        b = forward_native_layer(layer,x,enabled=True,top_k=2,sparse=True,rowwise=True)
        for candidate in (a,b):
            self.assertTrue(torch.equal(ref[0],candidate[0]))
            self.assertTrue(torch.equal(ref[1],candidate[1]))
            self.assertEqual(ref[2],candidate[2])
        omit = layer(x,omit_peer="second")
        out = forward_native_layer(layer,x,omit_peer="second")
        self.assertTrue(torch.equal(omit[0],out[0]))
        with self.assertRaises(ValueError):
            forward_native_layer(layer,x,enabled=True,omit_peer="second")

    def test_integration_does_not_register_or_remove_parameters(self):
        layer=NativeLayerFixture()
        before={name:id(p) for name,p in layer.named_parameters()}
        forward_native_layer(layer,torch.randn(1,2,3),enabled=True,
                             top_k=1,sparse=True,rowwise=True)
        self.assertEqual(before,{name:id(p) for name,p in layer.named_parameters()})


class AlignmentTests(unittest.TestCase):
    def test_fit_on_train_and_fresh_anchors(self):
        g = torch.Generator().manual_seed(18)
        w = torch.randn(4,3,generator=g)
        bias = torch.randn(3,generator=g)
        train = torch.randn(32,4,generator=g)
        hold = torch.randn(15,4,generator=g)
        bridge = fit_ridge_alignment(train,train@w+bias,ridge=1e-5)
        self.assertEqual(bridge.coefficient_count, 15)
        self.assertEqual(sum(p.numel() for p in bridge.parameters()),0)
        self.assertTrue(torch.allclose(bridge(hold),hold@w+bias,atol=1e-4))
        self.assertEqual(set(bridge.state_dict()), {"matrix","bias"})

    def test_disabled_same_object_and_strength_zero(self):
        x = torch.ones(3,4)
        self.assertIs(apply_alignment(x,None),x)
        self.assertIs(apply_alignment(x,None,enabled=True,strength=0),x)
        bridge = fit_ridge_alignment(torch.eye(4),torch.eye(4)*2)
        out = apply_alignment(x,bridge,enabled=True,strength=.5)
        self.assertTrue(torch.allclose(out,torch.lerp(x,bridge(x),.5)))

    def test_relational_invariant_to_rotation_and_teacher_detached(self):
        a = torch.tensor([[1.,0.],[0.,1.],[-1.,0.]],requires_grad=True)
        b = (a.detach() @ torch.tensor([[0.,1.],[-1.,0.]])).requires_grad_()
        self.assertLess(alignment_loss(a,b,relational=True).item(),1e-7)
        alignment_loss(a,b).backward()
        self.assertIsNotNone(a.grad)
        self.assertIsNone(b.grad)

    def test_empty_or_unbounded_anchors_rejected(self):
        a=torch.randn(3,2)
        with self.assertRaises(ValueError):
            fit_ridge_alignment(a,a,token_mask=torch.zeros(3,dtype=torch.bool))
        with self.assertRaises(ValueError):
            alignment_loss(a,a,relational=True,max_relational_anchors=2)


if __name__ == "__main__":
    unittest.main()
