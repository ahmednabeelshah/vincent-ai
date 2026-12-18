from dataclasses import replace
import unittest

import torch
from torch.nn import functional as F

from experiments import factorized_program_planner as old
from experiments import research_v2 as run
from vincent.research_v2.role_binding import RelationalSlotPlanner, MODES
from vincent.research_v2.controller import AdaptiveProgramController
from vincent.research_v2.continual import ConsolidationSchedule, answer_replay_losses, retention_review
from vincent.research_v2.search_gate import compare_panel, finalize_family
from vincent.research_v2.trading_admission import (build_sign_balanced_trading_cohorts,
                                                 verify_trace_admission_preflight, BoundedAsciiCodec)


class ResearchV2Tests(unittest.TestCase):
    def test_role_shape_mask_budget_and_gradients(self):
        rows = old.build("train",3)[:8]
        x,o,p,l = old.tensors(rows)
        counts=[]
        for mode in MODES:
            m=RelationalSlotPlanner(201,mode)
            op,ptr,loc,lexical=m(x)
            self.assertEqual(op.shape,(8,2,4))
            self.assertEqual(ptr.shape,(8,3,24))
            self.assertEqual(loc.shape,(8,2,24))
            self.assertEqual(lexical.shape,(8,24,4))
            self.assertTrue(torch.all(ptr.masked_select(x[:,None,:].ne(old.NUM))==-1e9))
            self.assertTrue(torch.all(loc.masked_select((x.eq(old.NUM)|x.eq(old.PAD))[:,None,:])==-1e9))
            torch.testing.assert_close(op.exp().sum(-1),torch.ones(8,2))
            old.loss_for(m,x,o,p,l).backward()
            for name in ("slots","encoder.qkv.weight","q.1.weight","lexical.0.weight"):
                grad=dict(m.named_parameters())[name].grad
                self.assertGreater(grad.abs().sum().item(),0,name)
                self.assertTrue(torch.isfinite(grad).all())
            counts.append(sum(z.numel() for z in m.parameters()))
        self.assertEqual(*counts)
        self.assertLessEqual(counts[0],32945)

    def test_new_panel_and_template_firewall(self):
        exclusion=old.build("dev",5)+old.build("fresh",5)+old.build("stress",5)
        fresh=run.panel("new_fresh",5,exclusion)
        stress=run.panel("novel_stress",5,exclusion,{run.semantic(r) for r in fresh})
        all_rows=exclusion+fresh+stress
        self.assertEqual(len({run.semantic(r) for r in all_rows}),len(all_rows))
        self.assertEqual(len(fresh),448)
        self.assertEqual(len(stress),448)
        self.assertFalse({r["template"] for r in stress}&{t for p in ("train","dev","fresh","stress") for t in old.templates(p)})
        with self.assertRaises(ValueError):
            run.panel("train",5,[])

    def test_cluster_gate_requires_unique_matched_binary_grids(self):
        ids=[str(i) for i in range(24)]
        kwargs=dict(question_ids=ids,seeds=[1,2,3,4],outcomes={"a":[[False]*24]*4,"b":[[True]*24]*4},
                    family=[("a","b")],resamples=1000)
        panel=compare_panel(**kwargs)
        rows=finalize_family([dict(panel,label="test")])
        self.assertEqual(rows[0]["question_clusters"],24)
        self.assertEqual(rows[0]["paired_seeds"],4)
        self.assertTrue(rows[0]["exploratory_superiority"])
        for change in (dict(question_ids=["x"]*24),dict(seeds=[1,1,2,3]),
                       dict(outcomes={"a":[[False]*24]*4,"b":[[2]*24]*4}),
                       dict(family=[("a","b"),("a","b")])):
            with self.assertRaises(ValueError):
                compare_panel(**(kwargs|change))

    def test_cluster_gate_retains_null(self):
        p=compare_panel(question_ids=[str(i) for i in range(16)],seeds=[1,2,3,4],
                        outcomes={"a":[[False]*16]*4,"b":[[False]*16]*4},
                        family=[("a","b")],resamples=1000)
        r=finalize_family([dict(p,label="null")])[0]
        self.assertFalse(r["exploratory_superiority"])
        self.assertEqual(r["holm_p"],1)

    def test_soft_halting_gradient_and_physical_inference(self):
        torch.manual_seed(41)
        ctrl=AdaptiveProgramController(width=16,classes=3,steps=4)
        x=torch.randn(8,16)
        out=ctrl(x)
        (F.nll_loss(out["log_probs"],torch.arange(8)%3)+.2*out["ponder"]).backward()
        self.assertGreater(ctrl.halt.weight.grad.abs().sum().item(),0)
        self.assertGreater(ctrl.router.weight.grad.abs().sum().item(),0)
        with torch.no_grad():
            ctrl.halt.weight.zero_()
            ctrl.halt.bias.fill_(8)
        ctrl.eval()
        calls=[]
        hooks=[m.register_forward_hook(lambda m,args,out:calls.append(args[0].shape[0])) for m in ctrl.experts]
        try:
            out=ctrl(x)
            self.assertTrue(torch.all(out["steps"]==1))
            self.assertEqual(out["expert_calls"],8)
            self.assertEqual(sum(calls),8)
        finally:
            for hook in hooks:hook.remove()

    def test_full_minimum_consolidation_and_retention(self):
        s=ConsolidationSchedule(16)
        self.assertEqual(s.boundary,8)
        self.assertEqual(s.weights(8)["phase"],"consolidation")
        with self.assertRaises(ValueError):
            ConsolidationSchedule(8)
        self.assertFalse(retention_review([True,False],[False,True],8)["followup_allowed"])
        self.assertFalse(retention_review([True],[True],7)["followup_allowed"])
        self.assertTrue(retention_review([True],[True],8)["followup_allowed"])

    def test_answer_only_kl_and_margin(self):
        torch.manual_seed(45)
        t=torch.randn(2,5,8)
        y=torch.tensor([[-100,-100,1,2,-100],[-100,2,3,-100,-100]])
        s=t.clone().requires_grad_(True)
        k,m=answer_replay_losses(s,t,y)
        self.assertAlmostEqual(k.item(),0,places=5)
        self.assertEqual(m.item(),0)
        k,m=answer_replay_losses(s*.1,t,y)
        self.assertGreater(m.item(),0)
        (k+m).backward()
        self.assertTrue(torch.all(s.grad[:,:-1][y[:,1:].eq(-100)]==0))
        self.assertGreater(s.grad.abs().sum().item(),0)
        with self.assertRaises(ValueError):
            answer_replay_losses(s,t,torch.full_like(y,-100))

    def test_trace_admission_and_reject_duplicate(self):
        cohorts=build_sign_balanced_trading_cohorts(train_per_sign=3,dev_per_sign=2,
                    confirm_per_sign=2,ood_per_sign=2,retention_per_sign=2)
        for group in cohorts.values():
            self.assertEqual(len({it.sign_class for it in group}),3)
        def check(c, length, decode):
            return verify_trace_admission_preflight(c,max_seq_len=length,max_new_tokens=decode,include_trace=True)
        self.assertFalse(check(cohorts,96,12)["admitted"])
        self.assertTrue(check(cohorts,192,64)["admitted"])
        bad=dict(cohorts,train=cohorts["train"]+[cohorts["train"][0]])
        self.assertFalse(check(bad,192,64)["admitted"])
        with self.assertRaises(ValueError):
            BoundedAsciiCodec().encode_item(cohorts["train"][0],max_seq_len=192,include_trace=True,allow_truncate=True)

    def test_antithetic_existing_branch_is_used_not_dead_adapter(self):
        from vincent.factory.antithetic import AntitheticResidualBranch
        report=AntitheticResidualBranch(16,rank=4).verify_step0_and_gradients()
        self.assertTrue(report["exact_step0_preserved"])
        self.assertTrue(report["down_grad_nonzero"])
        self.assertTrue(report["ref_frozen"])


if __name__ == "__main__":
    unittest.main()
