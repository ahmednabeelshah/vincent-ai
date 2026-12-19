import unittest
from scripts.vincent_native_feedback import validate

class Feedback(unittest.TestCase):
    def test_numeric_receipt(self):
        x=dict(schema=1,state="NO_QUALIFIED_REVIEWED_TRANSLATION",observed_at_ms=1000,
               attempts_24h=0,native_parameters=617426443,paid_compute=False)
        self.assertEqual(validate(x,now=2000),x)
        self.assertEqual(validate(dict(x,attempts_24h=4),now=2000)["attempts_24h"],4)
        for extra in ({"private_path":"x"},{"paid_compute":True},{"attempts_24h":-1}):
            with self.assertRaises(ValueError): validate(dict(x,**extra),now=2000)
        t=dict(run_id=1500000000000000,optimizer_steps=32,correct=48,tested=64,pair_both=25,pairs=32,
               full_parameters=617426443,actual_model=True,checkpoint_committed=True,parent_unchanged=True,
               eligible_research=True,result="SUCCESS",mechanism="curriculum")
        self.assertEqual(validate(dict(x,last_terminal=t),now=2000)["last_terminal"],t)
        with self.assertRaises(ValueError):validate(dict(x,last_terminal=dict(t,correct=65)),now=2000)
        with self.assertRaises(ValueError):validate(dict(x,last_terminal=dict(t,private_weight="x")),now=2000)
