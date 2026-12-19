import unittest
from experiments.v9b_r3.cpu_head_research import paired_counts,development_gate

class TestCPUHeadResearch(unittest.TestCase):
    def test_paired(self):
        self.assertEqual(paired_counts([True,False],[False,True]),{"tested":2,"correct":1,"wins":1,"losses":1})
    def test_no_selection_on_forgetting(self):
        r={"parent":[True]+[False]*35,"ce_only":[False]+[True]*35,"ce_replay_kl":[True]+[False]*35,"shuffled_replay_kl":[False]*36}
        self.assertIsNone(development_gate(r)[0])
    def test_no_selection_if_shuffled_ties(self):
        r={"parent":[False]*36,"ce_only":[True]*36,"ce_replay_kl":[True]*36,"shuffled_replay_kl":[True]*36}
        self.assertIsNone(development_gate(r)[0])
    def test_choose_on_development_only(self):
        r={"parent":[True]+[False]*35,"ce_only":[True]*4+[False]*32,"ce_replay_kl":[True]*5+[False]*31,"shuffled_replay_kl":[True]+[False]*35}
        self.assertEqual(development_gate(r)[0],"ce_replay_kl")
