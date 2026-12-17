import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
from time import perf_counter
import unittest

import torch
from experiments.v9b_engine.resources import memory
from experiments.v9b_engine.workload import fixture, stress, tensors
from experiments.v9b_round5.curriculum import make_row
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from .decision import diagnose, fork, gap
from .omission import omissions
from .private_probe import run


def row(tok, q, a):
    return make_row(tok, dict(id=q, provenance=dict(split="train", source_kind="generated_reference"),
                              messages=[dict(role="user",content=q),
                                        dict(role="assistant",content="ANSWER: "+a)]), 128)


class Probe(unittest.TestCase):
    def test_entry_and_registry(self):
        entry = Path("notebooks/research/cpu_unified_decision.py").read_bytes()
        tree = ast.parse(entry)
        assignments = {s.targets[0].id: s.value for s in tree.body
                       if isinstance(s, ast.Assign) and isinstance(s.targets[0], ast.Name)}
        files = ast.literal_eval(assignments["SOURCE_PINS"])
        for k,pin in files.items():
            data = Path(k).read_bytes()
            self.assertEqual(hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest(), pin, k)
        digest = hashlib.sha256(Path("experiments/vincent_unified/private_probe.py").read_bytes()).hexdigest()
        self.assertEqual(ast.literal_eval(assignments["RUNTIME_SHA"]), digest)
        with self.assertRaisesRegex(ValueError, "^private executor$"):
            run(Path.cwd(), lambda:None, {})
        root = Path("vincent/neural_fusion")
        ds = json.loads((root/"frontier_dataset_registry.json").read_text())["datasets"]
        evidence = json.loads((root/"dataset_evidence_receipt_2026-12-13.json").read_text())["sources"]
        self.assertEqual(len(ds), 29)
        self.assertEqual(len(set(d["repo"] for d in ds)), 29)
        self.assertEqual(Counter(d["repo"] for d in ds), Counter(d["repo"] for d in evidence))
        self.assertTrue(all(d["training_approved"] is False for d in ds))
        print("U_REGISTRY", json.dumps(dict(pins=len(files), admitted=0, registered=len(ds),
                                          triage=Counter(d["triage"] for d in evidence),
                                          entry=hashlib.sha256(entry).hexdigest())))

    def test_decision(self):
        tok = VincentNeutralTokenizer([])
        a,b,c = [row(tok,q,y) for q,y in (("left","11"),("right","12"),("third","1"))]
        self.assertIsNone(fork(tok,a,c))
        with self.assertRaises(ValueError):
            fork(tok,a,a)
        pair = fork(tok,a,b)
        self.assertEqual(pair[2],9)
        for prefix in pair[0]:
            self.assertTrue(tok.decode(prefix).endswith("ANSWER: 1"))
        fixed = torch.tensor([[8.,3.],[8.,3.]])
        self.assertEqual(float(gap(fixed,torch.tensor([0,1])).mean()),0.)
        model,_ = fixture(.03, 435)
        before = tensors(model.state_dict().items())
        result = diagnose(model,[pair],lambda:None)
        self.assertEqual(len(result["layer_lens"]),3)
        self.assertTrue(all(x>0 for x in result["bank_output_grad_l2"]))
        self.assertEqual(len(result["omission_effect"]),27)
        self.assertEqual(before,tensors(model.state_dict().items()))
        print("U_PROBE",json.dumps(result, allow_nan=False))

    def test_omission_replay(self):
        model,_ = fixture(.03, 809)
        model.eval()
        baseline = tensors(model.state_dict().items())
        times = []
        for i,width in enumerate((12,48,96,32)):
            ids, _ = stress(1,width)
            records = {}
            for fast in ([False,True] if i%2 == 0 else [True,False]):
                start = perf_counter()
                records[fast] = [tensors([("logits",z)]) for z in
                                 omissions(model,ids,model.peer_ids,lambda:None,fast=fast)]
                times.append(dict(width=width, replay=fast, seconds=perf_counter()-start))
            self.assertEqual(len(records[True]),27)
            self.assertEqual(records[True],records[False])
        self.assertEqual(tensors(model.state_dict().items()),baseline)
        self.assertTrue(all("forward" not in vars(p) for _,p in model.iter_peers()))
        print("U_REPLAY",json.dumps(dict(exact=108,timings=times,memory=memory())))
