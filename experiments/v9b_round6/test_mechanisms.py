import hashlib
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.v9b_engine.workload import tensors
from experiments.v9b_round5.fixture import synthetic
from experiments.v9b_round5.learning import objective as r5, ARMS as old
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from . import repair, data, recover, parity
from .lineage import Lineage


def optimizer(m):
    return torch.optim.AdamW(m.parameters(), lr=1e-5, foreach=False, fused=False)


class Repair(unittest.TestCase):
    def test_reference_gradients(self):
        m, _, pool = synthetic()
        row = pool.current[0]
        a, _ = r5(m, row, old["control"], 0, reference=True)
        a.backward()
        grad = tensors((n,p.grad) for n,p in m.named_parameters())
        m.zero_grad(set_to_none=True)
        b, _ = repair.objective(m, row)
        b.backward()
        self.assertTrue(torch.equal(a,b))
        self.assertEqual(grad,tensors((n,p.grad) for n,p in m.named_parameters()))

    def test_actual_displacement(self):
        p = {"a": torch.tensor([2., 3.]), "b": torch.tensor([-1.])}
        info = repair.project_displacement(p, {n:torch.zeros_like(t) for n,t in p.items()},
            {"a":torch.tensor([1.,0.]),"b":torch.ones(1)})
        self.assertEqual(info["projected_groups"],1)
        self.assertEqual(p["a"].tolist(),[0.,3.])
        self.assertEqual(p["b"].item(),-1.)

    def test_first_error(self):
        x = torch.tensor([[0.,2.],[2.,0.],[3.,1.]])
        self.assertEqual(repair._first_error(x,torch.tensor([-100,1,1])),1)
        self.assertIsNone(repair._first_error(x,torch.tensor([-100,0,0])))

    def test_all_peers_and_no_mutation(self):
        m, _, pool = synthetic()
        before = tensors(m.state_dict().items())
        m.eval()
        records = [repair.causal_credit(m,pool.dev[0],i) for i in range(27)]
        self.assertEqual(len({(r["depth"],r["bank"]) for r in records}),27)
        self.assertTrue(all(0 <= r["gate"] <= 1 for r in records))
        self.assertEqual(tensors(m.state_dict().items()),before)
        self.assertFalse(any(l.router._forward_pre_hooks for l in m.layers))

    def test_no_validation_updates(self):
        m, _, pool = synthetic()
        with self.assertRaises(ValueError):
            repair.update(m,optimizer(m),pool.dev[:1],pool.replay[:1])
        with self.assertRaises(ValueError):
            repair.update(m,optimizer(m),pool.current[:1],pool.replay[:1],"unapproved")

    def test_matching_multi_step_optimizers(self):
        m,t,_ = synthetic()
        rows = parity._rows(t)
        _,expected,ref = parity._trial(m,rows,"reference",lambda:None,None)
        self.assertEqual(ref["updates"],3)
        for mode in ("paged","uncut","fused"):
            with self.subTest(mode=mode):
                _,_,score = parity._trial(m,rows,mode,lambda:None,expected)
                self.assertEqual(score["status"],"EXACT",score)


class Recovery(unittest.TestCase):
    def setup_pair(self):
        torch.manual_seed(774)
        m = torch.nn.Linear(3,1)
        return m, optimizer(m)

    def advance(self,m,opt):
        value = torch.rand(1,3) * (random.random()+np.random.rand())
        m(value).sum().backward()
        opt.step()
        m.zero_grad(set_to_none=True)
        return tensors(m.state_dict().items()),tensors((str(i)+k,v)
            for i,s in enumerate(opt.state.values()) for k,v in s.items())

    def test_interrupt_and_resume(self):
        with Lineage.synthetic(dict(seed=774)) as log:
            m,opt = self.setup_pair()
            self.assertIsNone(log.restore(m,opt))
            self.advance(m,opt)
            receipt = log.save(m,opt,1,{"draw":1})
            snapshot = {name:{k:v.clone() for k,v in opt.state[p].items()}
                        for name,p in m.named_parameters()}
            expected = self.advance(m,opt)
            original = log._put
            def interrupt(name, raw):
                if name.startswith("commit-"):
                    raise InterruptedError()
                return original(name,raw)
            with patch.object(log,"_put",interrupt), self.assertRaises(InterruptedError):
                log.save(m,opt,2,{"draw":2})
            a,b = self.setup_pair()
            self.assertEqual(log.restore(a,b,expected_sha256=receipt["sha256"]),receipt)
            for name,p in a.named_parameters():
                self.assertEqual(list(b.state[p]),list(snapshot[name]))
                for key,value in snapshot[name].items():
                    self.assertTrue(torch.equal(b.state[p][key],value))
            self.assertEqual(self.advance(a,b),expected)
            second = log.save(a,b,2,{"draw":2})
            self.assertEqual(second["parent_sha256"],receipt["sha256"])
            self.assertGreater(log.audit(),1)
            with self.assertRaises(ValueError):
                log.restore(*self.setup_pair(),expected_sha256=receipt["sha256"])

    def test_corruption(self):
        with Lineage.synthetic(dict(seed=774)) as log:
            m,opt = self.setup_pair()
            log.restore(m,opt)
            self.advance(m,opt)
            log.save(m,opt,1,{})
            p = next(log.path.glob("*.safetensors"))
            p.write_bytes(bytes(p.stat().st_size))
            with self.assertRaises(ValueError):
                log.restore(*self.setup_pair())

    def test_wrong_parent(self):
        with Lineage.synthetic(dict(seed=774)) as log:
            m,opt = self.setup_pair()
            log.restore(m,opt)
            self.advance(m,opt)
            log.save(m,opt,1,{})
            a,b = self.setup_pair()
            with torch.no_grad():
                a.weight.add_(1)
            with self.assertRaises(ValueError):
                log.restore(a,b)

    def test_r4_sources(self):
        root = Path(__file__).resolve().parents[2]
        self.assertEqual(len(recover._source(root,"retention").parts),3)
        self.assertEqual(len(recover._source(root,"conflict").parts),1)

    def test_r4_restore(self):
        m,opt = self.setup_pair()
        self.advance(m,opt)
        state = dict(parent_manifest={}, completed_steps=10, data_indices=list(range(10)),
                     rng=torch.get_rng_state(), model_parameters=m.state_dict(),
                     optimizer=opt.state_dict())
        for part in state["optimizer"]["state"].values():
            part["step"].fill_(10)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)/"test.pt"
            torch.save(state,p)
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            source = recover.Source(h,((p.name,p.stat().st_size,h),))
            got = recover._read([p],source,lambda:None)
            fresh = self.setup_pair()[0]
            clone = recover._candidate(fresh,got,{},list(range(10)))
            self.assertEqual(tensors(m.named_parameters()),tensors(clone.named_parameters()))
            with self.assertRaises(ValueError):
                recover._candidate(fresh,got,{},list(reversed(range(10))))
            p.write_bytes(bytes(p.stat().st_size))
            with self.assertRaises(ValueError):
                recover._read([p],source,lambda:None)

    def test_private_paths_closed(self):
        with self.assertRaises(PermissionError):
            recover.evaluate_available(None,None,None,None,lambda:None)
        with self.assertRaises(ValueError):
            data.prepare_private(None,None,lambda:None)
        with self.assertRaises(ValueError):
            parity.evaluate(None,None,lambda:None)
        with self.assertRaises(ValueError):
            Lineage("/tmp/example","0"*64,{"run":1})


class Curriculum(unittest.TestCase):
    def example(self,i,q,answer,split="train"):
        return dict(id=str(i),provenance=dict(split=split,source_kind="synthetic_reference"),
                    messages=[dict(role="user",content=q),dict(role="assistant",content=answer)])

    def test_conflicting_examples_are_both_excluded(self):
        rows = [self.example(i,"Quiz number 42",str(i)) for i in range(2)]
        val = [self.example(20,"Other prompt","0","validation")]
        pool,audit = data._screen(VincentNeutralTokenizer([]),rows,val,
                                   data._Protected(["Never reuse"]),lambda:None,140)
        self.assertEqual(pool,[])
        self.assertEqual(audit["issues"]["conflicting_copies"],1)

    def test_nonlexical_rows_are_quarantined(self):
        rows = [self.example(0,"...","a"), self.example(1,"A paper fee","2")]
        val = [self.example(20,"...","0","validation")]
        pool,audit = data._screen(VincentNeutralTokenizer([]),rows,val,
                                   data._Protected(["Never reuse"]),lambda:None,140)
        self.assertEqual(len(pool),1)
        self.assertEqual(audit["issues"]["training_unscreenable"],1)
        self.assertEqual(audit["issues"]["validation_unscreenable"],1)

    def test_semantic_exclusion(self):
        deny = data._Protected(["Compute the sum of 3 and 4"])
        for q in ["total of 4 plus 3","compute the sum of 17 and 25"]:
            self.assertTrue(deny.hits(q,data.keys(q)))

    def test_capacity_schedule(self):
        train = [self.example(1,"A paper profit case","A"),self.example(2,"Cost for size","B")]
        val = [self.example(3,"Untouched case","C","validation")]
        cur,audit = data._prepare(VincentNeutralTokenizer([]),train,val,["Excluded topic"],
                                  lambda:None,261220,140)
        self.assertEqual(len(cur.tasks),16)
        self.assertFalse(audit["independent_acceptance_opened"])
        self.assertEqual([cur.sample(7,i)[0].domain for i in range(10)],
                         ["rule_0"]*5+["rule_1"]*5)
        self.assertEqual(cur.sample(7,15),cur.sample(7,15))
        with self.assertRaises(ValueError):
            cur.sample(7,15,{"foreign":1})
