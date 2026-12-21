import copy
import unittest
import torch

from experiments.deepseek_cooperation.engine import CooperationEngine, CooperativeMoELayer
from vincent.neural_fusion.vincent_native.architecture import (
    HeterogeneousPeerMoELayer, VincentNativeLM, CHECKPOINT_SCHEMA,
)

torch.set_num_threads(1)

def specs(n):
    return [dict(repo=f"fixture/peer.{i}", revision="fixture", kind="matrix_proj",
                 in_dim=5+i, out_dim=7+i) for i in range(n)]

def initialize(layer):
    with torch.no_grad():
        for p in layer.peers:
            p.weight_q.copy_(torch.randint(-10,11,p.weight_q.shape,dtype=torch.int8))
            p.weight_scale.fill_(.05)
    return layer

def layer(n=3, k=2):
    torch.manual_seed(17)
    return initialize(HeterogeneousPeerMoELayer(8,2,4,specs(n),top_k=k,max_seq_len=16)).requires_grad_(False)

def engine():
    return CooperationEngine([8,8,8],workspace=6,rank=3,gate_hidden=5,seed=11)

def fixture():
    torch.manual_seed(23)
    return tuple(torch.randn(3,4,8) for _ in range(3)), torch.ones(3,4,3,dtype=torch.bool)

class CooperationTests(unittest.TestCase):
    def test_deterministic_and_global_rng(self):
        rng = torch.random.get_rng_state().clone()
        a,b = engine(),engine()
        self.assertTrue(torch.equal(rng,torch.random.get_rng_state()))
        for p,q in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.equal(p,q))

    def test_alignment_heterogeneous_low_sample(self):
        e=CooperationEngine([4,9],workspace=6,rank=5)
        x=torch.randn(3,4)
        y=torch.randn(3,9)
        z=torch.randn(3,6)
        e.init_from_probes([x,y],z)
        self.assertEqual(e.send[0](x).shape,z.shape)
        self.assertTrue(torch.isfinite(e.receive[1](z)).all())
        self.assertTrue(torch.equal(e.send[1].in_map[2:],torch.zeros_like(e.send[1].in_map[2:])))
        # Exact orthogonal map on a full rank, paired fixture with offsets.
        e=CooperationEngine([4],workspace=4,rank=4)
        x=torch.randn(50,4)+2
        q=torch.linalg.qr(torch.randn(4,4))[0]
        z=x@q+3
        e.init_from_probes([x],z)
        torch.testing.assert_close(e.send[0](x),z,atol=1e-5,rtol=1e-5)

    def test_mask_and_noop(self):
        h,m=fixture()
        m[:,0]=False
        m[:,1,1:]=False
        m[:,2,2]=False
        out=engine()(h,m)
        for i in range(3):
            invisible=~(m[...,i] & (m.sum(-1)>=2))
            self.assertTrue(torch.equal(out[i][invisible],h[i][invisible]))
        self.assertFalse(torch.equal(out[0][:,3],h[0][:,3]))
        self.assertTrue(all(torch.equal(a,b) for a,b in zip(h,engine()(h,m,mode="no_comm"))))

    def test_no_self_and_cross_peer_content(self):
        h,m=fixture()
        e=engine()
        messages=[]
        hook=e.gates[0].register_forward_pre_hook(lambda _,a: messages.append(a[1].detach().clone()))
        e(h,m)
        e((h[0]+8,h[1],h[2]),m)
        e((h[0],h[1]+8,h[2]),m)
        hook.remove()
        self.assertTrue(torch.equal(messages[0],messages[1]))
        self.assertFalse(torch.equal(messages[0],messages[2]))

    def test_matched_controls_gradients_and_interventions(self):
        h,m=fixture()
        a,b=engine(),engine()
        self.assertEqual(sum(p.numel() for p in a.parameters()),sum(p.numel() for p in b.parameters()))
        for p,q in zip(a.parameters(),b.parameters()):
            self.assertTrue(torch.equal(p,q))
        for e,mode in ((a,"full"),(b,"self_only")):
            before=[p.detach().clone() for p in e.parameters()]
            opt=torch.optim.SGD(e.parameters(),lr=.1)
            loss=sum(x.square().mean() for x in e(h,m,mode=mode))
            loss.backward()
            self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in e.parameters()))
            opt.step()
            self.assertTrue(any(not torch.equal(p,q) for p,q in zip(e.parameters(),before)))
        with self.assertRaises(ValueError):
            a(h,m,mode="random_message")
        a.eval()
        for mode in ("random_message","shuffled_example"):
            x=a(h,m,mode=mode,seed=3)
            y=a(h,m,mode=mode,seed=3)
            self.assertTrue(all(torch.equal(p,q) for p,q in zip(x,y)))
            self.assertTrue(any(not torch.equal(p,q) for p,q in zip(x,a(h,m))))
        with self.assertRaises(ValueError):
            a(tuple(x[:1] for x in h),m[:1],mode="shuffled_example")

    def test_independent_noise_does_not_preserve_donor_magnitude(self):
        h,m=fixture()
        e=engine().eval()
        with self.assertRaises(ValueError):
            e(h,m,mode="random_independent")
        e.random_reference_rms.fill_(.3)
        a=e(h,m,mode="random_independent",seed=9)
        b=e((h[0],h[1]*100,h[2]+80),m,mode="random_independent",seed=9)
        self.assertTrue(torch.equal(a[0],b[0]))
        e.train()
        with self.assertRaises(ValueError):
            e(h,m,mode="random_independent")

    def test_degenerate_probes_and_seeded_shuffle(self):
        e=engine().eval()
        with self.assertRaises(ValueError):
            e.send[0].align(torch.ones(5,8),torch.ones(5,6))
        torch.manual_seed(100)
        h=tuple(torch.randn(12,4,8) for _ in range(3))
        m=torch.ones(12,4,3,dtype=torch.bool)
        a=e(h,m,mode="shuffled_example",seed=1)
        b=e(h,m,mode="shuffled_example",seed=2)
        self.assertTrue(any(not torch.equal(x,y) for x,y in zip(a,b)))

    def test_causal_peer_messages(self):
        h,m=fixture()
        e=engine().eval()
        changed=tuple(torch.cat([x[:,:2],x[:,2:]+50],dim=1) for x in h)
        for mode in ("full","self_only","shuffled_example"):
            first=e(h,m,mode=mode)
            second=e(changed,m,mode=mode)
            self.assertTrue(all(torch.equal(p[:,:2],q[:,:2]) for p,q in zip(first,second)))

    def test_disabled_native_exact(self):
        x=torch.randn(2,5,8)
        for n,k in ((1,1),(3,1),(3,2),(3,3)):
            native=layer(n,k)
            wrap=CooperativeMoELayer(native)
            for omit in (None,native.peer_ids[0]):
                expected=native(x,omit_peer=omit)
                actual=wrap(x,omit_peer=omit)
                self.assertTrue(torch.equal(expected[0],actual[0]))
                self.assertTrue(torch.equal(expected[1],actual[1]))
                self.assertEqual(expected[2],actual[2])

    def test_active_zero_gain_routing_parity(self):
        x=torch.randn(2,5,8)
        for n,k in ((1,1),(3,1),(3,2),(3,3)):
            native=layer(n,k)
            wrap=CooperativeMoELayer(native,mode="full")
            with torch.no_grad():
                for g in wrap.engine.gain: g.zero_()
            for omit in (None,native.peer_ids[0]):
                expected=native(x,omit_peer=omit)
                actual=wrap(x,omit_peer=omit)
                torch.testing.assert_close(expected[0],actual[0],rtol=0,atol=0)
                torch.testing.assert_close(expected[1],actual[1],rtol=0,atol=0)
                self.assertEqual(expected[2],actual[2])

    def test_real_layer_freeze_and_branch_execution(self):
        native=layer(3,3)
        before={k:t.clone() for k,t in native.state_dict().items()}
        wrap=CooperativeMoELayer(native,mode="full")
        calls=[0]*3
        def hook(i):
            def count(*_): calls[i]+=1
            return count
        hooks=[p.register_forward_hook(hook(i)) for i,p in enumerate(native.peers)]
        opt=torch.optim.Adam(wrap.engine.parameters(),lr=.01)
        old=[p.clone() for p in wrap.engine.parameters()]
        x=torch.randn(2,5,8)
        out,_,_=wrap(x,omit_peer=native.peer_ids[2])
        out.square().mean().backward()
        opt.step()
        for h in hooks: h.remove()
        self.assertEqual(calls,[1,1,0])
        self.assertTrue(any(not torch.equal(p,q) for p,q in zip(old,wrap.engine.parameters())))
        self.assertTrue(all(p.grad is None for p in native.parameters()))
        for k,t in native.state_dict().items():
            self.assertTrue(torch.equal(t,before[k]),k)
        with self.assertRaises(ValueError):
            CooperativeMoELayer(layer().requires_grad_(True))

    def test_native_lm_head_parity_and_overlay_grad(self):
        config=dict(schema=CHECKPOINT_SCHEMA,source_backbone=None,vocab_size=32,d_model=8,
                    num_heads=2,kv_latent_dim=4,max_seq_len=16,layer_peer_specs=[specs(3)],top_k=3)
        base=VincentNativeLM(config)
        initialize(base.layers[0])
        base.requires_grad_(False)
        reference=copy.deepcopy(base)
        base.layers[0]=CooperativeMoELayer(base.layers[0],workspace=6,rank=3)
        ids=torch.randint(0,32,(2,5))
        original=reference(ids,labels=ids)
        disabled=base(ids,labels=ids)
        for name in ("logits","hidden","aux_loss","ce_loss","loss"):
            self.assertTrue(torch.equal(original[name],disabled[name]),name)
        base.layers[0].mode="full"
        active=base(ids,labels=ids)
        active["loss"].backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum()>0 for p in base.layers[0].engine.parameters()))
        self.assertTrue(all(p.grad is None for p in base.lm_head.parameters()))
        self.assertTrue(torch.equal(base.lm_head.weight,reference.lm_head.weight))

if __name__ == "__main__":
    unittest.main()
