"""New unit-only scientific audit regressions; does not rerun old experiments."""
import unittest

from vincent.factory import CurriculumEngine
from vincent.scientist.clustered_stats import paired_question_cluster_inference
from vincent.scientist.trading_output_audit import (
    arithmetic_oracle, audit_public_trading_contract,
)


class QuestionClusterInferenceTest(unittest.TestCase):
    def test_repeating_same_two_questions_100_seeds_does_not_inflate_n(self):
        a = [[False, False] for _ in range(100)]
        b = [[True, True] for _ in range(100)]
        v = paired_question_cluster_inference(a, b)
        self.assertEqual(v.question_clusters, 2)
        self.assertEqual(v.paired_seeds, 100)
        self.assertEqual(v.two_sided_signflip_p, 0.5)

    def test_no_effect_and_bounds(self):
        a = [[True, False, True], [True, False, True]]
        v = paired_question_cluster_inference(a, a)
        self.assertEqual(v.two_sided_signflip_p, 1.0)
        self.assertEqual(v.mean_delta, 0.0)
        with self.assertRaises(ValueError):
            paired_question_cluster_inference([[True, False]], [[True]])
        with self.assertRaises(ValueError):
            paired_question_cluster_inference([], [])

    def test_five_question_paired_exact_not_seed_pseudoreplication(self):
        a = [[False] * 5 for _ in range(5)]
        b = [[True] * 5 for _ in range(5)]
        v = paired_question_cluster_inference(a, b)
        self.assertEqual(v.question_clusters, 5)
        self.assertEqual(v.two_sided_signflip_p, 0.0625)


class TradingOutputContractTest(unittest.TestCase):
    def test_exact_independent_oracle_and_answer_roundtrip(self):
        sample = CurriculumEngine(master_seed=261401).build_split_panel(
            ["trading"], split="train", per_domain=40, complexity=1
        )
        rec = audit_public_trading_contract(sample)
        self.assertEqual(rec["oracle_exact"], len(sample))
        self.assertEqual(rec["answer_target_complete"], len(sample))
        self.assertEqual(rec["answer_token_roundtrip_exact"], len(sample))
        self.assertEqual(rec["answer_extraction_oracle_exact"], len(sample))
        self.assertFalse(rec["generated_reasoning_improved"])
        self.assertEqual(
            arithmetic_oracle(
                "TRADING long qty=3 entry=100 exit=110 fee_per_side=2 funding=1 net_pnl | ANSWER:"
            ),
            17,
        )

    def test_reject_unsupported_prompt(self):
        with self.assertRaises(ValueError):
            arithmetic_oracle("TRADING unclear")
        with self.assertRaises(ValueError):
            audit_public_trading_contract([])
        with self.assertRaises(ValueError):
            audit_public_trading_contract(
                CurriculumEngine().build_split_panel(
                    ["trading"], split="train", per_domain=1
                ), max_seq_len=20
            )


if __name__ == "__main__":
    unittest.main()
