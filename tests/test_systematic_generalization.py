import unittest

import torch

from experiments.systematic_generalization import (
    ARMS, SEEDS, FRESH, STEPS, BATCH, POSITION_CAP, FRESH_N,
    SPARSE_N, TRAIN_N, DEV_N, NeuralColumns, panels, encode_inputs,
    encode_labels, size, score, transition_coverage,
)
from vincent.factory.contracts import model_state_digest


class SystematicGeneralizationTests(unittest.TestCase):
    def test_pinned_panels_and_commutativity_firewall(self):
        data = panels()
        self.assertEqual(data, panels())
        self.assertEqual((len(data["sparse"]), len(data["diverse"]), len(data["development"])),
                         (SPARSE_N, TRAIN_N, DEV_N))
        self.assertTrue(set(data["sparse"]) < set(data["diverse"]))
        other = [p for k, rows in data.items() if k != "sparse" for p in rows]
        self.assertEqual(len(other), len(set(other)))
        self.assertTrue(all(a <= b for a,b in other))
        for split, digits in zip(FRESH, (2,3,4)):
            self.assertEqual(len(data[split]), FRESH_N)
            self.assertTrue(all(10**(digits-1) <= a <= b < 10**digits for a,b in data[split]))
        self.assertGreater(transition_coverage(data["diverse"])["unique_local_digit_carry_cases"],
                           transition_coverage(data["sparse"])["unique_local_digit_carry_cases"])

    def test_inputs_and_labels_are_separate_and_aligned(self):
        self.assertEqual(encode_inputs([(99,99)],2).tolist(), [[[9,9],[9,9],[0,0]]])
        self.assertEqual(encode_labels([(99,99)],2).tolist(), [[8,9,1]])
        self.assertEqual(encode_inputs([(100,101)],3).tolist(), [[[0,1],[0,0],[1,1],[0,0]]])
        self.assertEqual(encode_labels([(100,101)],3).tolist(), [[1,0,2,0]])
        with self.assertRaisesRegex(ValueError, "pair width"):
            encode_inputs([(99,10)],2)

    def test_matched_parameters_and_shared_initialization(self):
        models = [NeuralColumns(mode, 314) for mode in ("attention","recurrent","reset")]
        self.assertEqual(len({size(m) for m in models}), 1)
        self.assertEqual(model_state_digest(models[1]), model_state_digest(models[2]))
        for m in models[1:]:
            self.assertTrue(torch.equal(models[0].embed.weight, m.embed.weight))
            self.assertTrue(torch.equal(models[0].head.weight, m.head.weight))
            self.assertTrue(torch.equal(models[0].input_proj.weight, m.input_proj.weight))

    def test_causal_prefix_and_history_ablation(self):
        x = encode_inputs([(123,456),(333,555)],3)
        future = x.clone()
        future[:,2:] = 8
        earlier = x.clone()
        earlier[:,0] = 7
        for mode in ("attention","recurrent","reset"):
            m = NeuralColumns(mode, 271)
            torch.testing.assert_close(m(x)[:,:2],m(future)[:,:2],atol=1e-6,rtol=1e-5)
            self.assertEqual(tuple(m(x).shape), (2,4,10))
        recurrent, reset = NeuralColumns("recurrent",271), NeuralColumns("reset",271)
        torch.testing.assert_close(recurrent(x)[:,0],reset(x)[:,0],atol=1e-6,rtol=1e-5)
        torch.testing.assert_close(reset(x)[:,1:],reset(earlier)[:,1:],atol=1e-6,rtol=1e-5)
        self.assertGreater(float((recurrent(x)[:,1:]-recurrent(earlier)[:,1:]).abs().max().detach()), 1e-6)

    def test_every_model_parameter_participates_in_learning(self):
        for mode in ("attention","recurrent","reset"):
            m = NeuralColumns(mode, 123)
            x = encode_inputs([(12,99),(43,89),(13,15),(47,98)],2)
            y = encode_labels([(12,99),(43,89),(13,15),(47,98)],2)
            loss = torch.nn.functional.cross_entropy(m(x).flatten(0,1),y.flatten())
            loss.backward()
            for name,p in m.named_parameters():
                self.assertIsNotNone(p.grad,name)
                self.assertTrue(bool(torch.isfinite(p.grad).all()),name)
                self.assertGreater(float(p.grad.abs().sum()),0.,name)

    def test_exact_scoring_and_budget(self):
        # Mock prediction model, not a research arm: all zero logits -> digit zero.
        class Zeros(torch.nn.Module):
            def forward(self,x):
                return torch.zeros(x.shape[0],x.shape[1],10)
        r = score(Zeros(),[(10,10),(99,99)],2)
        self.assertEqual(r["exact"],0.)
        self.assertEqual(r["bits"],"00")
        self.assertAlmostEqual(r["digit"],2/6,places=6)
        self.assertEqual(POSITION_CAP,len(ARMS)*len(SEEDS)*STEPS*BATCH*3)
        self.assertLessEqual(POSITION_CAP,1_000_000)
