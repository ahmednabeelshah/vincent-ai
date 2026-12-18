import hashlib
import unittest
from dataclasses import replace
from .qualification_gate import Arm, REQUIRED, qualify
def h(x):return hashlib.sha256(str(x).encode()).hexdigest()
class Gate(unittest.TestCase):
    def arms(self):
        return {name:Arm(name,h("p"),h("panel"),h("parser"),h("schedule"),
            0 if name=="parent" else 40,0 if name=="parent" else 1000,
            0 if name=="parent" else 100,0 if name=="parent" else 100,
            0 if name=="parent" else 20,0 if name=="parent" else 1.,100,2.,300,400,
            False,False,{h("ret"):True},
            {h(i):("f",name=="content_history" or i<5) for i in range(30)}) for name in REQUIRED}
    def test_synthetic_never_admitted(self):
        a=self.arms()
        r=qualify(a,[("content_history","history_control"),("content_history","parent")])
        self.assertTrue(all(x["quality"] and x["holm_pass"] for x in r["comparisons"]))
        self.assertFalse(r["review_eligible"])
        self.assertFalse(r["promotion_allowed"])
    def test_retention_and_budget(self):
        a=self.arms();a["content_history"]=replace(a["content_history"],actual=True,
                    retained={h("ret"):False},context_tokens=1001)
        r=qualify(a,[("content_history","history_control")])
        self.assertFalse(r["comparisons"][0]["quality"])
        self.assertFalse(r["comparisons"][0]["matched"])
        with self.assertRaises(ValueError):
            qualify({k:v for k,v in a.items() if k!="history_control"},[("content_history","parent")])
