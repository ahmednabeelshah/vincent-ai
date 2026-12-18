import json
import unittest
import torch
from experiments.v9b_engine.workload import fixture,stress,tensors
from .content_history import attach_content,ContentCache
from .content_decode import audited_generate

class ContentTests(unittest.TestCase):
    def test_native_identity_and_audited_nonzero_readout(self):
        m,info=fixture(.03,12349)
        m.eval()
        x,y=stress(1,24)
        with torch.no_grad():
            before=m(x,labels=y)
            old=tensors(m.state_dict().items())
            mem=attach_content(m,rank=12);mem.eval()
            enabled=m(x,labels=y,memory_enabled=True)
            for k in ("logits","hidden","loss","ce_loss","aux_loss"):
                self.assertTrue(torch.equal(before[k],enabled[k]),k)
            self.assertEqual(old,tensors((n,p) for n,p in m.state_dict().items() if not n.startswith("unified_memory.")))
            self.assertEqual((info["peers"],info["blocks"]),(27,56))
            torch.manual_seed(678);mem.output.weight.normal_(std=.03)
            self.assertFalse(torch.equal(before["logits"],m(x,memory_enabled=True)["logits"]))
            h=before["hidden"]
            cache=ContentCache(mem,h.shape[1])
            incremental=torch.stack([cache.step(v) for v in h.unbind(1)],1)
            self.assertTrue(torch.allclose(incremental,mem(h),atol=1e-6,rtol=1e-5))
            changed=h.clone();changed[:,10:]+=3
            self.assertTrue(torch.equal(mem(h)[:,:10],mem(changed)[:,:10]))
            with self.assertRaisesRegex(ValueError,"capacity"):
                cache.step(h[:,0])
            proof=[]
            for n in (8,16,24):
                g,r=audited_generate(m,x[:,:n],steps=8)
                self.assertEqual(len(g),8)
                proof.append(dict(prefix=n,**r))
            print("N_CONTENT_NATIVE",json.dumps(dict(peers=27,blocks=56,actual_weights=False,
                initial_identity=True,nonzero_readout=True,causal=True,generated_audits=24,proof=proof)))
            with torch.no_grad():mem.output.weight.add_(.001)
            with self.assertRaisesRegex(ValueError,"stale"):
                cache.step(h[:,0])
