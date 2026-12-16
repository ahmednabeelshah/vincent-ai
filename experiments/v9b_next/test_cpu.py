"""Local graph, intervention, optimization and isolation contracts."""
import json
import unittest
import torch
from .common import R3, ROOT, HERE, INV, catalog, frozen, SEEDS, check
from .panels import prompt, panels, screen
from .communication import (encode, identifiers, capture_all, listen, transplant, path_effects,
                            resolve, forward, compare)
from .features import cache_key, FrozenFeatures, extract, hash_tensor, train_arm, schedule, ARMS
from .performance import train_rows, decision
from .crossover import exact_setting
from test_native import fixture

def setUpModule():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)

class Graph(unittest.TestCase):
    def setUp(self):
        self.model,self.tok=fixture(torch,127)
        self.rows=panels()["A"][:4]
        self.x,self.pos=encode(self.rows,self.tok,512)
        self.before=frozen(self.model)

    def test_receipts(self):
        self.assertEqual(catalog()["receipt_score"],12)
        self.assertEqual(catalog()["unresolved_private_ids"],9)
        self.assertEqual(catalog()["blocks_per_bank"],{2:25,3:2})
        self.assertEqual(catalog()["archived_initial_graph_only"]["nonzero"],29)
        self.assertIs(json.loads((ROOT/"vercel.json").read_text())["git"]["deploymentEnabled"],False)

    def test_new_exposures(self):
        m=screen(panels())
        self.assertEqual((m["prior"],m["rendered"],m["unique"]),(14436,576,384))
        self.assertFalse(m["sealed"])
        self.assertEqual(m,json.loads((HERE/"results/communication.json").read_text())["screen"])

    def test_matched_retrieval(self):
        for split,rows in panels().items():
            for row in rows:
                matched=prompt(row,"retrieve")
                wrong=prompt(row,"wrong")
                self.assertEqual(len(matched),len(wrong))
                self.assertTrue(matched.splitlines()[0].endswith("="+row["answer"]))
                self.assertFalse(wrong.splitlines()[0].endswith("="+row["answer"]))
                self.assertEqual(prompt(dict(row,answer="never used"),"retrieve"),matched)
                self.assertEqual(matched,prompt(dict(row,records=row["records"][::-1]),"retrieve"))
        with self.assertRaises(ValueError): encode(self.rows,self.tok,3)

    def test_donor_index(self):
        h=torch.arange(4*4).reshape(4,4,1)
        last=torch.tensor([1,2,0,3])
        for xor in (1,2):
            z=transplant(last,xor)(None,None,h)
            for j,k in enumerate(last):
                self.assertEqual(int(z[j,k]),int(h[j^xor,last[j^xor]]))
                self.assertEqual(int((z[j]!=h[j]).sum()),1)

    def test_all_nodes_and_omission(self):
        mods,_=resolve(self.model)
        info=identifiers(self.model,mods)
        with torch.inference_mode():
            z,states,gates=capture_all(self.model,self.x,self.pos,mods)
            self.assertEqual((len(states),len(gates)),(83,27))
            for layer in self.model.layers:
                self.assertTrue(torch.allclose(sum(gates[k] for k in layer.peer_ids),torch.ones(4)))
            values=path_effects(self.model,mods,info,self.x,self.pos,self.rows,
                                [self.tok.encode(str(i))[0] for i in range(10)],lambda:None)
            self.assertEqual(len(values),83)
            self.assertTrue(torch.equal(z,forward(self.model,self.x,self.pos)[0]))
        self.assertEqual(self.before,frozen(self.model))

    def test_exception_restores_hooks(self):
        module=self.model.layers[0].router
        with self.assertRaises(RuntimeError):
            with listen([(module,transplant(self.pos,1))]):
                raise RuntimeError("abort")
        self.assertFalse(module._forward_hooks)
        self.assertEqual(frozen(self.model),self.before)

    def test_incomplete_inventory(self):
        first=next(iter(self.model.config["peer_expansion"].values()))
        first.pop()
        with self.assertRaises(ValueError): resolve(self.model)

    def test_probe_is_not_native(self):
        r=json.loads((HERE/"results/communication.json").read_text())
        self.assertFalse(r["native_V9B"] or r["promotion"])
        self.assertEqual(set(r["nodes"]),{x["id"] for x in INV["blocks"]+INV["sources"]})
        self.assertEqual(r["intervention_forwards"],3984)
        self.assertTrue(all(len(v["contrast_by_seed_AB"])==6 for v in r["nodes"].values()))
        self.assertFalse(any(v["eligible_for_training"] for v in r["paired_screen"].values()))

class Cache(unittest.TestCase):
    def setUp(self):
        self.model,self.tok=fixture(torch,127)
        self.rows=train_rows(self.tok)[0][:4]
        self.cache=FrozenFeatures(1024**2)
        self.args=(self.model,self.tok,self.rows,"test")
        self.reference=self.cache.populate(*self.args)

    def test_causal_suffix_and_cache_hit(self):
        hidden,y=self.cache.read(*self.args)
        targets=[i for r in self.rows for i in r["labels"][1:] if i!=-100]
        self.assertEqual(y.tolist(),targets)
        self.assertEqual(y[-2:].tolist(),[self.tok.special_to_id["<|vincent_end|>"],self.tok.eos_token_id])
        self.assertEqual(hash_tensor(hidden),hash_tensor(extract(*self.args[:3],False)[0]))
        hidden.zero_()
        self.assertEqual(hash_tensor(self.reference[0]),hash_tensor(self.cache.read(*self.args)[0]))

    def test_stale_identity_and_row_order(self):
        for rows,key in ((self.rows[::-1],"test"),(self.rows,"changed")):
            with self.assertRaises(ValueError): self.cache.read(self.model,self.tok,rows,key)
        self.rows[0]["labels"][-1]=1
        with self.assertRaises(ValueError): self.cache.read(*self.args)

    def test_weight_drift(self):
        self.model.layers[0].peers[0].gains[0].add_(.001)
        with self.assertRaises(ValueError): self.cache.read(*self.args)

    def test_corrupt_and_cleared(self):
        self.cache.tensors[0][0,0]+=1
        with self.assertRaises(ValueError): self.cache.read(*self.args)
        self.cache.clear()
        with self.assertRaises(ValueError): self.cache.read(*self.args)

    def test_live_hook_and_optimizer_rejected(self):
        with listen([(self.model.layers[0],lambda m,a,y:y)]):
            with self.assertRaises(ValueError): self.cache.read(*self.args)
        self.model.lm_head.weight.requires_grad_(True)
        with self.assertRaises(ValueError): self.cache.read(*self.args)

    def test_budget(self):
        with self.assertRaises(ValueError): FrozenFeatures(1).populate(*self.args)

class Performance(unittest.TestCase):
    def test_no_fast_wrong_or_slow_setting(self):
        for args in ((False,4,1,4,1),(True,1,2,2,1),(True,2,1,1,2)):
            result=decision(*args)
            self.assertNotEqual(result["local_screen"],"PASS")
        settings={"1x3":dict(warm=.5,per_seed_speedup=[1.25,1.5,.97],**decision(True,2,1,2,1))}
        self.assertEqual(exact_setting(settings),"1x1")

    def test_optimizer_replay(self):
        model,tok=fixture(torch,127)
        fit,rep=(extract(model,tok,rows,True) for rows in train_rows(tok))
        report=json.loads((HERE/"results/performance.json").read_text())
        plan=schedule(fit,rep)
        self.assertEqual(len(plan[0]),64)
        expected=report["training"]["timings"]["threads1_workers1"]["proof"]
        original=frozen(model)
        for name,ref in zip(ARMS,expected,strict=True):
            row,_=train_arm(name,model.lm_head.weight.detach(),fit,rep,plan,audit=True)
            self.assertEqual(row["mode"],ref["mode"])
            self.assertEqual(row["trajectory"],ref["trajectory"])
        self.assertEqual(original,frozen(model))

    def test_crossover_consistency(self):
        r=json.loads((HERE/"results/crossover.json").read_text())
        for shape in ("small","representative"):
            stats=r[shape]["settings"]
            self.assertEqual(exact_setting(stats),r[shape]["scope_only"])
            for arm in stats.values():
                self.assertEqual(len(arm["seconds"]),12)
                if arm["exact"]:
                    self.assertEqual(arm["proofs"],stats["1x1"]["proofs"])
                self.assertFalse(arm["applied_to_parent"])
