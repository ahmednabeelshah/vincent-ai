import json
from pathlib import Path
import tempfile
import unittest
from vincent.quant.evaluation import rtx_eval_resume as R
class ResumeTests(unittest.TestCase):
 def test_records(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d)/"base_replies.jsonl"
   p.write_text('{"item":"a","text":"x"}\n')
   self.assertEqual(R.read_records(p)[1],{"a":"x"})
   p.write_text('{"item":"a","text":"x"}\n{"item":"a","text":"y"}\n')
   with self.assertRaises(RuntimeError): R.read_records(p)
 def test_choose(self):
  r={a:{m:{"gen_seconds":s,"gen_pass":True} for m,s in zip(R.MODES,(10,4,2))} for a in ("candidate","base")}
  self.assertEqual(R.choose(r,"gen"),"resident_batch2")
  r["base"]["resident_batch2"]["gen_pass"]=False
  self.assertEqual(R.choose(r,"gen"),"resident_scalar")
  r["candidate"]["resident_scalar"]["gen_pass"]=False
  self.assertEqual(R.choose(r,"gen"),"scalar")
 def test_notebook(self):
  n=json.loads(Path("notebooks/vincent_quant_32b_rtx_eval_resume.ipynb").read_text())
  for i in (5,7,9,23,27):
   compile("".join(n["cells"][i]["source"]),str(i),"exec")
  self.assertIn("refuses any training","".join(n["cells"][23]["source"]))
if __name__=="__main__": unittest.main()
