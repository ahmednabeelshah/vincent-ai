import unittest
from experiments.v9b_r3.cpu_accuracy_gate import evaluate_cpu_gate,DOMAINS

class TestCpuGate(unittest.TestCase):
    def panels(self):
        return ([{"id":f"h{i}","correct":True} for i in range(176)],
                [{"id":f"{d}{i}","domain":d,"correct":True} for d in DOMAINS for i in range(256)])
    def verified(self):
        return dict(native_cpu_verified=True,independent_custody_verified=True,control_gates_verified=True,checkpoint_preserved=True)
    def run_gate(self,h,t,**kw):
        return evaluate_cpu_gate(h,t,{"previous":12,"lost":0},{"tested":128,"assertions":0},**kw)
    def test_perfect_verified_not_auto_launch(self):
        h,t=self.panels()
        r=self.run_gate(h,t,**self.verified())
        self.assertTrue(r["cpu_100_percent_gate_passed"])
        self.assertFalse(r["gpu_submission_authorized"])
    def test_one_miss_blocks(self):
        h,t=self.panels();t[-1]["correct"]=False
        self.assertFalse(self.run_gate(h,t,**self.verified())["cpu_100_percent_gate_passed"])
    def test_synthetic_perfect_not_verified(self):
        h,t=self.panels()
        self.assertFalse(self.run_gate(h,t)["cpu_100_percent_gate_passed"])
    def test_incomplete(self):
        h,t=self.panels()
        with self.assertRaises(ValueError): self.run_gate(h,t[:-1],**self.verified())
