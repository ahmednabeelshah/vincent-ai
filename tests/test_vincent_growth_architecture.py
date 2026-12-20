"""CPU contracts on random native fixture weights; no private data or models."""
import tempfile
import unittest
from pathlib import Path

import torch
from experiments.v9b_engine.workload import fixture, stress, tensors
from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.growth_architecture import estimate
from experiments.vincent_unified.scoped_snapshot import baseline, save, restore
from experiments.vincent_unified.autonomous_native import bind_plan, NativeResearch, _atomic
from experiments.vincent_unified.growth_verifier import make_verifier
from experiments.vincent_unified.growth_controller import digest
from test_vincent_growth_architecture_policy import campaign
from test_vincent_growth_controller import sign, verify
import time

PARENT="a"*64
PLAN="b"*64


def arch(e):
    return dict(width=e.model.d_model,heads=e.model.num_heads,layers=len(e.model.layers),
                parameter_coefficients=e.conversion["existing"],
                persistent_coefficients=e.conversion["added"],max_added_parameters=400_000)


class NativeArchitecture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_exact_initial_parity_and_parent_inventory_all_growth_modes(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("readout","width","depth","experts"):
                with self.subTest(kind=kind):
                    e=Unified(fixture(.03,261217)[0],Path(tmp),chunk=4096)
                    try:
                        a=arch(e);g=dict(kind=kind,layer=-1 if kind=="readout" else 0,size=2)
                        x,_=stress(1,8)
                        with torch.no_grad():
                            before=e.model(x)
                        ref=baseline(e,PARENT)
                        peers=tuple(e.model.peer_ids)
                        blocks=sum(len(p.blocks) for _,p in e.model.iter_peers())
                        names=e.expand_architecture(g,a,max_snapshot_bytes=16<<20)
                        self.assertEqual(sum(e.opt.params[n].numel() for n in names),
                                         estimate(g,a)["added_parameters"])
                        with torch.no_grad():
                            after=e.model(x)
                        self.assertTrue(torch.equal(before["logits"],after["logits"]))
                        self.assertTrue(torch.equal(before["aux_loss"],after["aux_loss"]))
                        self.assertEqual(before["routing_weights"],after["routing_weights"])
                        self.assertEqual(tuple(e.model.peer_ids),peers)
                        self.assertEqual(len(peers),27)
                        self.assertEqual(blocks,56)
                        self.assertEqual(sum(len(p.blocks) for _,p in e.model.iter_peers()),blocks)
                        e.switch("adaptive",names)
                        e.update(lambda m:m(x,labels=x)["loss"],gradient_ram_bytes=2<<20)
                        self.assertEqual(set(e.opt.count),set(names))
                        dest=Path(tmp)/(kind+".snapshot")
                        receipt=save(e,ref,PARENT,PLAN,e.steps,dest,max_bytes=16<<20)
                        b=Unified(fixture(.03,261217)[0],Path(tmp),chunk=4096)
                        try:
                            b.expand_architecture(g,a,max_snapshot_bytes=16<<20)
                            self.assertEqual(restore(b,ref,PARENT,PLAN,dest,receipt["sha256"],
                                                     max_bytes=16<<20),1)
                            self.assertEqual(tensors(e.opt.params.items()),tensors(b.opt.params.items()))
                            self.assertEqual(tensors(e.opt.items()),tensors(b.opt.items()))
                            self.assertEqual(e.opt.count,b.opt.count)
                            with torch.no_grad():
                                self.assertTrue(torch.equal(e.model(x)["logits"],b.model(x)["logits"]))
                        finally:b.close()
                    finally:e.close()

    def test_completed_v2_controller_proposes_fresh_plan(self):
        rows = {part:[dict(id=part,semantic=part,ids=[i,1],labels=[-100,1])]
                for i,part in enumerate(("train","dev","retention"),2)}
        p,e=campaign("depth")
        plan,bound=bind_plan(rows,parent=p["parent"],source=p["source"],tokenizer=p["tokenizer"],
                              seed=1,arms=p["arms"],steps=8,max_ticks=18,max_bytes=1_000_000,
                              context=8,vocab=32,eos=1,generation_limit=2,
                              architecture=p["architecture"])
        with tempfile.TemporaryDirectory() as tmp:
            def forbidden(*args):raise AssertionError("no model or training during proposal")
            c=NativeResearch(Path(tmp).resolve(),plan,bound,forbidden,lambda:None)
            _atomic(c.journal,dict(plan=c.pin,ticks=18,current=None,completed=[dict(arm=0),dict(arm=1)],
                                  status="COMPLETE",promotion_allowed=False,scientific_admission=False))
            now=int(time.time())
            e.update(campaign=digest(plan),data=plan["data"],issued_at=now-1,expires_at=now+60)
            result=c.run(1,growth_evidence=sign(e),verify_growth_evidence=verify)["growth"]
            self.assertEqual(result["status"],"PROPOSE_GROWTH",result)
            self.assertEqual(result["next_plan"]["architecture"],plan["architecture"])
            self.assertEqual(result["next_plan"]["seed"],4)
            self.assertFalse(result["execution_allowed"])

    def test_two_signers_and_independent_receipt_verifier(self):
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        a,b=Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()
        pa,pb=a.public_key().public_bytes_raw(),b.public_key().public_bytes_raw()
        payload=b"synthetic unit test"
        signature=a.sign(payload).hex()+"."+b.sign(payload).hex()
        v=make_verifier(pa,pb,lambda data:data==payload)
        self.assertTrue(v(payload,signature))
        self.assertFalse(v(payload+b"!",signature))
        self.assertFalse(v(payload,a.sign(payload).hex()+"."+a.sign(payload).hex()))
        self.assertFalse(make_verifier(pa,pb,lambda data:False)(payload,signature))
        with self.assertRaises(ValueError):
            make_verifier(pa,pa,lambda data:True)


if __name__=="__main__":
    unittest.main()
