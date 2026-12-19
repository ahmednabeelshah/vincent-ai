"""Synthetic public contracts only: real 27-bank topology, small random weights."""
import unittest
import os
if os.getenv("GITHUB_ACTIONS")=="true":
    from experiments.v9b_engine.resources import enter
    admission=enter(threads=2,limit=4*1024**3)
    print("VINCENT_B_RESOURCE",admission,flush=True)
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
        names={n[:-2] for n,b in m.named_buffers() if n.endswith("_q")}
        report=promote_disposable(m)
        self.assertEqual(report["added"],info["int8_elements"])
        with torch.no_grad(): self.assertTrue(torch.equal(ref,m(x)["logits"]))
        m.train(); opt=torch.optim.Adam(m.parameters(),lr=.0003,foreach=False)
        z=m(x)["logits"][:,:-1]; loss=torch.nn.functional.cross_entropy(z.reshape(-1,z.shape[-1]),x[:,1:].reshape(-1)); loss.backward()
        ps=dict(m.named_parameters())
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in ps.values()))
        self.assertEqual(len(names),report["added_tensors"])
        converted={n:ps[n] for n in sorted(names)}
        self.assertEqual(sum(p.numel() for p in converted.values()),report["added"])
        zero=[n for n,p in converted.items() if not torch.count_nonzero(p.grad)]
        before={n:p.detach().clone() for n,p in converted.items()}
        opt.step()
        unchanged=[n for n,p in converted.items() if torch.equal(before[n],p)]
        print("VINCENT_B_SYNTHETIC_UPDATE",dict(added_tensors=len(names),zero_grad=len(zero),unchanged=len(unchanged),loss=float(loss.detach()),total=report["total"]),flush=True)
        self.assertFalse(zero,zero)
        self.assertFalse(unchanged,unchanged)
    def test_unknown_buffer_rejected_before_mutation(self):
        m,_=fixture(.03,261217)
        m.register_buffer("unknown_neural",torch.ones(1))
        with self.assertRaises(ValueError): promote_disposable(m)
        self.assertTrue(any(n.endswith("_q") for n,_ in m.named_buffers()))

if __name__=="__main__": unittest.main()
