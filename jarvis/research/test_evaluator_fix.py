import unittest
from evaluator_fix import evaluate, feedback_eligible

class EvaluatorFixTests(unittest.TestCase):
    def test_numeric_equations_and_units(self):
        cases = [
            ("FINAL: gcd(56,42) = 14", "14"),
            ("FINAL: 8!/6! = 8 * 7 = 56", "56"),
            ("FINAL: 108 km", "108"),
            ("FINAL: 17 // 5 equals 3", "3"),
            ("FINAL: 13 + 16 = 29", "29"),
            ("FINAL: 3**6 = 729", "729"),
        ]
        for raw, gold in cases:
            with self.subTest(raw=raw):
                self.assertTrue(evaluate(raw, gold, "number").semantic_correct)

    def test_format_and_semantics_are_separate(self):
        result = evaluate("The next prime after 59 is 61.", "61", "number")
        self.assertTrue(result.semantic_correct)
        self.assertFalse(result.format_ok)

    def test_quotes_do_not_break_exact_text(self):
        self.assertTrue(evaluate("FINAL: 'reviled'", "reviled", "text").semantic_correct)

    def test_feedback_requires_independent_verifier(self):
        result = evaluate("FINAL: 22", "22", "number")
        self.assertFalse(feedback_eligible(result, independent_verifier=False))
        self.assertTrue(feedback_eligible(result, independent_verifier=True))

    def test_wrong_numeric_answer_stays_wrong(self):
        self.assertFalse(evaluate("FINAL: 13", "29", "number").semantic_correct)

if __name__ == "__main__":
    unittest.main()
