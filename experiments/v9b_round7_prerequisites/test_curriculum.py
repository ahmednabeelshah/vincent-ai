import unittest
from .curriculum import *
from .schedule import schedules
from vincent.neural_fusion.vincent_native.pilot_acceptance import numeric_answer
from decimal import Decimal
class Curriculum(unittest.TestCase):
    def test_counts(self):
        r=validate()
        expected=sum(4*len(b)**2+4*len(b)**3 for b in BANDS.values())
        self.assertEqual(r["unique_prompts"],expected)
        self.assertFalse(r["private_admission"])
        for s in BANDS:
            for depth in (1,2):
                for t in build(s,depth):
                    for form in (False,True):
                        r=render(t,form)
                        self.assertEqual(numeric_answer(r["answer"]),Decimal(r["expected"]))
    def test_order_and_negative(self):
        a=Task("train",2,(("add",3),("multiply",4)))
        b=Task("train",2,(("multiply",4),("add",3)))
        self.assertEqual(solve(a)[-1],20);self.assertEqual(solve(b)[-1],11)
        self.assertEqual(solve(Task("train",2,(("subtract",9),)))[-1],-7)
        with self.assertRaises(ValueError):solve(Task("train",2,(("divide",3),)))
    def test_gates(self):
        a={op:[False]*25 for op in OPS};b={op:[True]*25 for op in OPS}
        self.assertEqual(prerequisite_gate(a,b)["status"],"PREREQUISITES_MET_DEV_ONLY")
        b["add"][0]=False
        self.assertEqual(prerequisite_gate(a,b)["status"],"HOLD_PREREQUISITES")
        with self.assertRaises(ValueError):prerequisite_gate(a,{})
    def test_equal_lr_budget(self):
        for r in (1e-5,1e-4,3e-4):
            a=schedules(r)
            self.assertAlmostEqual(sum(a["constant"]),sum(a["warm_cosine"]),places=14)
            self.assertTrue(all(0<v<.001 for v in a["warm_cosine"]))
            self.assertLess(a["warm_cosine"][0],a["warm_cosine"][3])
            self.assertLess(a["warm_cosine"][-1],a["warm_cosine"][4])
