import unittest
import torch
from experiments.vincent_unified.native_gradient_audit import audit_and_propose


class NativeGradientAudit(unittest.TestCase):
    def call(self, task, retention, params, scopes, budget=12, update=4, **kw):
        return audit_and_propose(task, retention, params, scopes,
                                 probe_coefficient_limit=budget,
                                 update_coefficient_limit=update, **kw)

    def test_alignment_conflict_and_detachment(self):
        p = {n: torch.nn.Parameter(torch.ones(2)) for n in ("a","b","c")}
        p["a"].grad = torch.full_like(p["a"], 9)
        task = 2*p["a"].sum() + p["b"].sum() + p["c"].detach().sum()
        retention = p["a"].sum() - p["b"].sum() + p["c"].sum()
        result = self.call(task, retention, p, {n:[n] for n in p})
        self.assertEqual(result["selected_scopes"], ["a"])
        self.assertEqual(result["scope_reports"]["b"]["status"], "CONFLICT")
        self.assertEqual(result["scope_reports"]["c"]["status"], "DISCONNECTED_TASK")
        self.assertEqual(result["selected_coefficients"], 2)
        self.assertFalse(result["training_authorized"])
        self.assertEqual(result["optimizer_steps"], 0)
        self.assertTrue(torch.equal(p["a"].grad, torch.full_like(p["a"],9)))
        self.assertIsNone(p["b"].grad)
        self.assertTrue(all(torch.equal(v,torch.ones_like(v)) for v in p.values()))

    def test_budget_and_tie_break(self):
        p = {n: torch.nn.Parameter(torch.ones(2)) for n in ("z","a","big")}
        task = p["z"].sum()+p["a"].sum()+3*p["big"].sum()
        r = self.call(task, task, p, {n:[n] for n in p}, update=4)
        self.assertEqual(r["selected_scopes"], ["big","a"])
        self.assertEqual(r["selected_coefficients"], 4)

    def test_frozen_zero_and_retention_disconnection(self):
        p = {n: torch.nn.Parameter(torch.ones(2)) for n in ("f","z","r")}
        p["f"].requires_grad_(False)
        task = 0*p["z"].sum() + p["r"].sum()
        retention = p["z"].sum()
        r = self.call(task, retention, p, {n:[n] for n in p})
        self.assertEqual(r["status"], "HOLD_NO_COMPATIBLE_SCOPE")
        self.assertEqual(r["scope_reports"]["f"]["status"], "FROZEN")
        self.assertEqual(r["scope_reports"]["z"]["status"], "ZERO_TASK_GRADIENT")
        self.assertEqual(r["scope_reports"]["r"]["status"], "DISCONNECTED_RETENTION")

    def test_preflight_rejects_budget_overlap_alias_and_invalid_loss(self):
        p = {"a":torch.nn.Parameter(torch.ones(2))}
        q=p["a"].sum()
        with self.assertRaisesRegex(ValueError,"PROBE_COEFFICIENT_LIMIT"):
            self.call(q,q,p,{"a":["a"]},budget=1,update=1)
        with self.assertRaisesRegex(ValueError,"PROBE_SCOPE_OVERLAP"):
            self.call(q,q,p,{"a":["a"],"b":["a"]})
        with self.assertRaisesRegex(ValueError,"PROBE_PARAMETER_INVALID_OR_ALIAS"):
            self.call(q,q,{"a":p["a"],"b":p["a"]},{"a":["a"],"b":["b"]})
        with self.assertRaisesRegex(ValueError,"PROBE_LOSS_INVALID"):
            self.call(q*float("nan"),q,p,{"a":["a"]})

    def test_nonfinite_gradient_with_finite_loss_is_rejected(self):
        p={"a":torch.nn.Parameter(torch.zeros(2))}
        task=p["a"].sqrt().sum()
        with self.assertRaisesRegex(ValueError,"PROBE_NONFINITE_GRADIENT"):
            self.call(task,p["a"].sum(),p,{"a":["a"]})

    def test_tiny_norms_not_underflowed(self):
        p={"a":torch.nn.Parameter(torch.ones(2))}
        task=p["a"].sum()*1e-30
        r=self.call(task,task,p,{"a":["a"]})
        self.assertEqual(r["scope_reports"]["a"]["status"],"ELIGIBLE")
        self.assertAlmostEqual(r["scope_reports"]["a"]["paired_cosine"],1.0)

    def test_group_is_indivisible(self):
        p={n:torch.nn.Parameter(torch.ones(2)) for n in ("a","b")}
        q=p["a"].sum()+p["b"].detach().sum()
        r=self.call(q,q,p,{"both":["a","b"]})
        self.assertEqual(r["selected_scopes"],[])
        self.assertEqual(r["scope_reports"]["both"]["disconnected_task_coefficients"],2)


if __name__ == "__main__":
    unittest.main()
