import os
import unittest
from unittest.mock import patch
from experiments.v9b_r3.private_cpu_parity import paired_decode,parity_fields

class Gate(unittest.TestCase):
    def call(self,wrong=False):
        expected=[dict(generated_ids=[1],generated_text="fixture")]
        def ref(*a,**kw):
            self.assertEqual(kw["batch_size"],3)
            self.assertEqual(kw["max_new_tokens"],64)
            return expected
        def fast(*a,report,**kw):
            report["mode"]="incremental"
            return [] if wrong else expected.copy()
        report={}
        with patch.dict(os.environ,{"GITHUB_ACTIONS":"false","VINCENT_CPU_PROFILE":"bounded"}):
            out=paired_decode(None,None,["fixture"],ref,fast,lambda:None,report=report)
        self.assertEqual(out,expected)
        self.assertEqual(report["exact"],not wrong)
    def test_exact(self):
        self.call()
    def test_mismatch_reference(self):
        self.call(True)
    def test_public_denied(self):
        with patch.dict(os.environ,{"GITHUB_ACTIONS":"true"}):
            with self.assertRaises(ValueError):
                paired_decode(None,None,["fixture"],None,None,None,report={})
    def test_missing_or_changed_fields(self):
        keys=("loss","gradient","weight","mean","variance","steps","frozen","rng")
        a=dict.fromkeys(keys,1)
        self.assertTrue(parity_fields(a,a))
        self.assertFalse(parity_fields(a,{}))
        for key in keys:
            self.assertFalse(parity_fields(a,dict(a,**{key:2})))

if __name__=="__main__":
    unittest.main()
