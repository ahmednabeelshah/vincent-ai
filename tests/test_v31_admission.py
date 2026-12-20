import unittest
from experiments.vincent_unified.v31_admission import dataset_evidence,experiment_manifest,admit_github_public_cpu
class Admission(unittest.TestCase):
 def test_dataset_quarantined(self): self.assertFalse(dataset_evidence("d","src","a"*64,"lic","prov")["admitted"])
 def test_a0_a4_non_promotable(self):
  for s in ("A0","A1","A2","A3","A4"): self.assertFalse(experiment_manifest(s,"src","b"*64,"c"*64,1)["promotion_allowed"])
 def test_cpu_fail_closed(self):
  e={"GITHUB_ACTIONS":"true","RUNNER_OS":"Linux","VINCENT_CPU_PROFILE":"github-public"}
  self.assertEqual(admit_github_public_cpu(e,4,16*1024**3)["status"],"READY")
  self.assertEqual(admit_github_public_cpu({},4,16*1024**3)["status"],"HOLD")
if __name__=="__main__": unittest.main()
