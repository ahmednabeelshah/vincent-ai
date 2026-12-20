"""Synthetic signed architecture policy contracts; no native weight access."""
import copy
import unittest

from experiments.vincent_unified.growth_architecture import (
    spec, estimate, parameter_count, increasing,
)
from experiments.vincent_unified.growth_controller import evaluate_growth, digest
from test_vincent_growth_controller import fixture, sign, verify, NOW, PLAN, BASE_PARAMETERS, BASE_PERSISTENT


def campaign(kind):
    arch=dict(width=16,heads=2,layers=3,parameter_coefficients=BASE_PARAMETERS,
              persistent_coefficients=BASE_PERSISTENT,max_added_parameters=10000)
    old=dict(kind=kind,layer=-1 if kind=="readout" else 0,size=1)
    new=dict(old,size=2)
    plan=dict(PLAN,architecture=arch,arms=[dict(growth=old,lr=.001),dict(growth=new,lr=.001)])
    e=fixture()
    for k in ("width","control_rank","candidate_rank","signature"):
        e.pop(k)
    e.update(schema="native-growth-evidence-2",campaign=digest(plan),architecture=arch,
             control=old,candidate=new)
    return plan,e


class ArchitecturePolicy(unittest.TestCase):
    def test_each_growth_mode(self):
        for kind in ("readout","width","depth","experts"):
            with self.subTest(kind=kind):
                plan,e=campaign(kind)
                d=evaluate_growth(plan,sign(e),verify_evidence=verify,now=NOW)
                self.assertEqual(d["status"],"PROPOSE_GROWTH",d)
                self.assertEqual(d["next_arms"],plan["arms"])
                self.assertEqual(d["candidate_added_trainable_parameters"],
                                 parameter_count(e["candidate"],e["architecture"]))
                self.assertFalse(d["execution_allowed"])
                self.assertFalse(d["promotion_allowed"])

    def test_invalid_architecture_growth_holds(self):
        plan,e=campaign("depth")
        e["candidate"]=dict(e["candidate"],layer=1)
        self.assertEqual(evaluate_growth(plan,sign(e),verify_evidence=verify,now=NOW)["status"],"HOLD")
        plan,e=campaign("depth")
        e["architecture"]=dict(e["architecture"],width=32)
        self.assertEqual(evaluate_growth(plan,sign(e),verify_evidence=verify,now=NOW)["reason"],
                         "NATIVE_PARENT_INVENTORY_MISMATCH")

    def test_budget_and_count(self):
        plan,e=campaign("depth")
        a=e["architecture"]
        self.assertEqual(estimate(e["candidate"],a)["snapshot_tensor_bytes"],12*8*16*16*2)
        with self.assertRaises(ValueError):
            spec(e["candidate"],dict(a,max_added_parameters=8))
        self.assertFalse(increasing(e["candidate"],e["control"],a))

    def test_future_parent_requires_new_signed_inventory(self):
        plan,e=campaign("width")
        plan=copy.deepcopy(plan);e=copy.deepcopy(e)
        plan["architecture"]["parameter_coefficients"]+=2048
        e.update(architecture=plan["architecture"],base_parameters=BASE_PARAMETERS+2048,
                 campaign=digest(plan))
        d=evaluate_growth(plan,sign(e),verify_evidence=verify,now=NOW)
        self.assertEqual(d["status"],"PROPOSE_GROWTH",d)
        self.assertEqual(d["parent_parameter_coefficients"],BASE_PARAMETERS+2048)


if __name__=="__main__":
    unittest.main()
