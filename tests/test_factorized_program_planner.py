import unittest
import torch
from experiments.factorized_program_planner import (
    OPS, PAIRS, HELDOUT, DEV_PAIRS, TRAIN_PAIRS, TEST_PAIRS, MODES, NUM,
    templates, tokenize, render, build, tensors, FactorizedPlanner, loss_for, infer,
)

class FactorizationTests(unittest.TestCase):
    def test_split_templates(self):
        t={k:set(templates(k)) for k in ("train","dev","fresh","stress")}
        for i,(a,x) in enumerate(t.items()):
            for b,y in list(t.items())[i+1:]:
                self.assertFalse(x & y)
        for phase,all_t in t.items():
            for template in all_t:
                row=render(("subtraction","multiply_digit"),(841,123,5,999),template,(0,1))
                self.assertEqual(tokenize(row["text"]).count(NUM),4)

    def test_pair_isolation(self):
        self.assertEqual(set(PAIRS),set(TRAIN_PAIRS)|set(DEV_PAIRS)|set(HELDOUT))
        self.assertFalse(set(TRAIN_PAIRS)&set(DEV_PAIRS))
        self.assertFalse(set(TRAIN_PAIRS)&set(HELDOUT))
        self.assertFalse(set(DEV_PAIRS)&set(HELDOUT))
        self.assertFalse(set(DEV_PAIRS)&set(TEST_PAIRS))
        for t in OPS:
            self.assertTrue(any(p[0]==t for p in TRAIN_PAIRS))
            self.assertTrue(any(p[1]==t for p in TRAIN_PAIRS))

    def test_masks_and_supervised_gradient(self):
        template=templates("train")[0]
        rows=[render(("addition","divide_digit"),
                     (123,456,7,987),template,(0,0))]
        x,o,p,l=tensors(rows)
        for mode in MODES:
            m=FactorizedPlanner(77,mode)
            op,ptr,loc,lexical=m(x)
            self.assertEqual(op.shape,(1,2,4))
            self.assertTrue(torch.gather(x,1,ptr.argmax(-1)).eq(NUM).all())
            self.assertTrue(torch.gather(x,1,loc.argmax(-1)).ne(NUM).all())
            self.assertTrue(torch.gather(x,1,loc.argmax(-1)).ne(0).all())
            loss=loss_for(m,x,o,p,l)
            self.assertTrue(torch.isfinite(loss))
            loss.backward()
            if mode=="role_supervised":
                self.assertIsNotNone(m.lexical[-1].weight.grad)
                self.assertGreater(float(m.lexical[-1].weight.grad.abs().sum()),0)
            self.assertEqual(len(infer(m,rows)),1)

    def test_partition_firewall(self):
        dev=build("dev",5)
        fresh=build("fresh",5)
        stress=build("stress",5)
        def key(r): return tuple(r["pair"]),tuple(r["values"][:3])
        self.assertFalse({key(r) for r in dev}&{key(r) for r in fresh})
        self.assertFalse({key(r) for r in dev}&{key(r) for r in stress})
        self.assertFalse({key(r) for r in fresh}&{key(r) for r in stress})
        self.assertEqual(len(fresh),448)
        self.assertEqual(len(stress),448)
        with self.assertRaises(ValueError): build("train",5)
