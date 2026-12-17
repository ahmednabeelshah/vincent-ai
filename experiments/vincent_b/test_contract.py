"""Synthetic public contracts only: real 27-bank topology, small random weights."""
import unittest
import torch
from .inventory import classify
from .convert import promote_disposable
from experiments.v9b_engine.workload import fixture,stress

class FullNetworkTests(unittest.TestCase):
    def test_inventory(self):
        d=classify({"x.weight_q":("I8",(3,4)),"x.weight_scale":("F32",(3,)),
                    "x.decay_logits":("F32",(2,)),"x.bridge":("F32",(2,4))})
        self.assertEqual(d["full_network_elements"],22)
        self.assertEqual(d["serialized_payload_bytes"],64)
        self.assertEqual(d["fp32_adam_weight_gradient_moments_bytes"],352)
        with self.assertRaises(ValueError): classify({"a_q":("I8",(3,4))})
    def test_actual_native_classes_synthetic_weights(self):
        torch.set_num_threads(2)
        m,info=fixture(.03,261217)
        self.assertEqual((info["peers"],info["blocks"]),(27,56))
        x,_=stress(1,12)
        m.eval()
        with torch.no_grad(): ref=m(x)["logits"].clone()
        report=promote_disposable(m)
        self.assertEqual(report["added"],info["int8_elements"])
        with torch.no_grad(): self.assertTrue(torch.equal(ref,m(x)["logits"]))
        m.train(); opt=torch.optim.SGD(m.parameters(),lr=.001)
        loss=m(x)["logits"].square().mean(); loss.backward()
        ps=dict(m.named_parameters())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps.values()))
        converted=[p for n,p in ps.items() if n.rsplit(".",1)[-1] in ("gate","up","down","weight","norm_weight") and (".base." in n or ".blocks." in n)]
        self.assertTrue(converted)
        before=[p.detach().clone() for p in converted]
        opt.step()
        self.assertTrue(all(not torch.equal(a,b) for a,b in zip(before,converted)))
    def test_unknown_buffer_rejected_before_mutation(self):
        m,_=fixture(.03,261217)
        m.register_buffer("unknown_neural",torch.ones(1))
        with self.assertRaises(ValueError): promote_disposable(m)
        self.assertTrue(any(n.endswith("_q") for n,_ in m.named_buffers()))

if __name__=="__main__": unittest.main()
