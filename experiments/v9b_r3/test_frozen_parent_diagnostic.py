import unittest
from decimal import Decimal
from experiments.v9b_r3.frozen_parent_diagnostic import classify,aggregate

def parser(s):
    if s.startswith("ANSWER: "):
        try: return Decimal(s[8:])
        except Exception: pass
    return None

class TestFrozenDiagnostic(unittest.TestCase):
    def test_categories(self):
        for text,label in [("ANSWER: 12","correct"),("ANSWER: 13","parsed_wrong"),("answer: 12","format_only_correct"),("13","format_and_value_wrong"),("unknown","unparsed_other")]:
            self.assertEqual(classify(text,12,parser),label)
    def test_complete(self):
        rows=[{"family":"add","expected":"12"}]*2
        self.assertEqual(aggregate(rows,[{"generated_text":"ANSWER: 12"},{"generated_text":"12"}],parser)["overall"],{"correct":1,"format_only_correct":1,"tested":2})
        with self.assertRaises(ValueError): aggregate(rows,[],parser)

    def test_no_rescue_of_wrong_values(self):
        self.assertEqual(classify("answer: 14",12,parser),"format_and_value_wrong")
        self.assertEqual(classify("ANSWER: 14",12,parser),"parsed_wrong")
        self.assertEqual(classify("ANSWER: 12\nANSWER: 13",12,parser),"unparsed_other")
