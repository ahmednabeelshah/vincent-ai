import importlib.util, unittest, json
from graph_study import run, teacher, data, digest, HERE
from replicate import inputs, counterfactual, source_audit, block_overlap

class NativeReadout(unittest.TestCase):
    def test_families(self):
        panels=data()
        q=[r[0] for items in panels.values() for r in items]
        past=inputs()[2]+[q for name in "CD" for p in counterfactual(name) for q,_ in p]
        block_overlap(q,past)
        self.assertEqual(source_audit(q)["new_prompt_digest"],digest(q))
        for bank in panels.values():
            self.assertTrue(all(x[1]!=y[1] for x,y in zip(bank[::2],bank[1::2])))
        pred=teacher(panels["train"])
        self.assertEqual(int(((pred>.5)==[r[1] for r in panels["train"]]).sum()),224)
    @unittest.skipUnless(importlib.util.find_spec("torch"),"PyTorch CPU installed in GitHub CI")
    def test_cross_domain(self):
        import torch
        evidence=run(torch)
        self.assertFalse(evidence["promotion"])
        self.assertEqual(len(evidence["results"]),3)
        for x in evidence["results"]:
            print("CROSS_SEED",json.dumps(x,sort_keys=True),flush=True)
        print("CROSS_SUMMARY",json.dumps({k:v for k,v in evidence.items() if k!="results"},sort_keys=True),flush=True)
        path=HERE/"results/graph_study.json"
        if path.is_file():
            self.assertEqual(json.loads(json.dumps(evidence)),json.loads(path.read_text())["measured"])
