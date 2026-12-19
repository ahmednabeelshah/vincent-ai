import unittest
from collections import Counter
from experiments.vincent_unified.supervised_pairs import (
    SKILLS,paired_rows,pair_indices,diagnostics,choose_policy,eligible,next_research,margin_loss)


class PairedLearning(unittest.TestCase):
    def test_matched_rows_and_split_disjointness(self):
        previous=set()
        for name,n in (("train",192),("development",48),("challenge",64)):
            rows=paired_rows(name)
            self.assertEqual(len(rows),n)
            self.assertEqual(rows,paired_rows(name))
            self.assertEqual(len(pair_indices(rows)),n//2)
            count=Counter((r.skill,r.answer) for r in rows)
            self.assertEqual(set(count.values()),{n//8})
            identities={r.identity for r in rows}|{r.pair for r in rows}
            self.assertFalse(previous&identities)
            previous|=identities
            for i,j in pair_indices(rows):
                self.assertEqual((rows[i].answer,rows[j].answer),("Y","N"))
                self.assertNotEqual(rows[i].prompt,rows[j].prompt)
    def test_constant_answer_detected(self):
        rows=paired_rows("development")
        d=diagnostics(rows,["Y"]*len(rows),[r.answer=="Y" for r in rows])
        self.assertEqual((d["correct"],d["pair_both"],d["pair_same_label"],d["true_n_correct"]),(24,0,24,0))
        self.assertFalse(eligible(d))
        self.assertEqual(choose_policy(d)["mode"],"contrastive_repair")
        self.assertEqual(next_research(d,False),"test_upstream_representation_not_more_head_steps")
    def test_perfect_and_termination_failure(self):
        rows=paired_rows("development");gold=[r.answer for r in rows]
        d=diagnostics(rows,gold,[True]*len(rows))
        self.assertTrue(eligible(d))
        self.assertEqual(d["pair_both"],24)
        self.assertEqual(choose_policy(d)["mode"],"consolidate_discrimination")
        fail=diagnostics(rows,gold,[False]*len(rows))
        self.assertEqual(choose_policy(fail)["mode"],"termination_repair")
        self.assertFalse(eligible(fail))
    def test_invalid_predictions_and_binary_diagnostic(self):
        rows=paired_rows("development")
        d=diagnostics(rows,["OTHER"]*len(rows),[False]*len(rows),[r.answer for r in rows])
        self.assertEqual((d["predicted_other"],d["correct"],d["binary_correct"],d["binary_pair_both"]),(48,0,48,24))
        self.assertFalse(eligible(d))
        self.assertEqual(next_research(d,False),"repair_unrestricted_output")
    def test_missing_pair_and_incorrect_completion_rejected(self):
        rows=paired_rows("development")
        with self.assertRaises(ValueError):pair_indices(rows[:-1])
        with self.assertRaises(ValueError):diagnostics(rows,["OTHER"]*len(rows),[True]*len(rows))
        with self.assertRaises(ValueError):diagnostics(rows,[],[])
    def test_loss_discrimination_and_gradient(self):
        import torch
        good=torch.tensor([[3.,-3.],[-3.,3.]])
        bad=good.flip(0)
        constant=torch.tensor([[3.,-3.],[3.,-3.]])
        self.assertLess(margin_loss(good,0,1),margin_loss(constant,0,1))
        self.assertLess(margin_loss(constant,0,1),margin_loss(bad,0,1))
        z=torch.zeros((2,2),requires_grad=True)
        margin_loss(z,0,1).backward()
        self.assertLess(float(z.grad[0,0]),0)
        self.assertLess(float(z.grad[1,1]),0)
        self.assertGreater(float(z.grad[0,1]),0)
        self.assertGreater(float(z.grad[1,0]),0)
    def test_feature_sensitivity_counts(self):
        import torch
        from experiments.vincent_unified.supervised_pair_native import feature_diagnostics
        rows=paired_rows("development")
        z=torch.ones((len(rows),3,4))
        self.assertEqual(feature_diagnostics(rows,z)["identical_pairs"],24)
        for i,j in pair_indices(rows):z[j,0,0]=3.
        d=feature_diagnostics(rows,z)
        self.assertEqual(d["identical_pairs"],0)
        self.assertGreater(d["mean_relative_pair_distance"],0.)


if __name__=="__main__":unittest.main()
