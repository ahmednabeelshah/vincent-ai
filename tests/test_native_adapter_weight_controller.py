"""Public random native fixture contracts, never actual-model learning evidence."""
import tempfile
import unittest
from pathlib import Path

import torch
from experiments.v9b_engine.workload import fixture, stress, tensors
from experiments.vincent_unified.engine import Unified
from experiments.vincent_unified.scoped_snapshot import baseline, save, restore
from experiments.vincent_unified.autonomous_native import bind_plan, NativeResearch
from vincent.neural_fusion.expanded_fusion import PeerBlockBank

PARENT = "a"*64
PLAN = "b"*64
BUDGET = 16 << 20
PARAMS = 100000

def engine(root, lr=.001):
    return Unified(fixture(.03, 261217)[0], root, lr=lr, chunk=4096)

def configure(e, mode):
    return e.configure_adapter_weights(mode, max_parameters=PARAMS, max_snapshot_bytes=BUDGET)

class AdapterWeightController(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_native_parity_scope_and_task_dependence(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("static", "contextual"):
                with self.subTest(mode=mode):
                    e = engine(Path(tmp))
                    try:
                        x,y = stress(2,8)
                        with torch.no_grad():
                            before = e.model(x)["logits"]
                        ref = baseline(e,PARENT)
                        active = configure(e,mode)
                        self.assertTrue(torch.equal(before,e.model(x)["logits"]))
                        self.assertTrue(all(name.endswith(".weight_controller") for name in active))
                        self.assertTrue(all(p.requires_grad == (n in active) for n,p in e.opt.params.items()))
                        bank = next(p for _,p in e.model.iter_peers() if isinstance(p,PeerBlockBank))
                        result = e.update(lambda m:e.adapter_objective(x,y),gradient_ram_bytes=2<<20)
                        self.assertGreater(result["nonzero"],0)
                        self.assertTrue(set(e.opt.count) and set(e.opt.count)<=set(active))
                        self.assertTrue(all(not result["update"]["changed"][n]
                                            for n in result["update"]["skipped_zero_gradient"]))
                        from experiments.vincent_b.stream import digest
                        self.assertTrue(all(digest(e.opt.params[n])==v for n,v in ref["tensors"].items()))
                        with torch.no_grad():
                            self.assertFalse(torch.equal(before,e.model(x)["logits"]))
                            h=torch.stack([torch.ones(e.model.d_model),-torch.ones(e.model.d_model)])[None]
                            # Isolate the learned weighting function, with a known nonzero projection.
                            bank.weight_controller.fill_(.1)
                            gains=bank.effective_gains(h)
                            self.assertEqual(gains.shape[-1],len(bank.blocks))
                            self.assertTrue(((gains-bank.gains).abs()<=.250001).all())
                            self.assertEqual(torch.equal(gains[:,0],gains[:,1]),mode=="static")
                    finally:
                        e.close()

    def test_unselected_bank_does_not_decay_or_advance(self):
        # A legitimate zero gradient must not apply stale momentum or decay.
        with tempfile.TemporaryDirectory() as tmp:
            e=engine(Path(tmp))
            try:
                active=configure(e,"contextual")
                self.assertGreaterEqual(len(active),2)
                # Prime both moments, then give only one bank a nonzero signal.
                def objective(selected):
                    return sum(p.sum()*(1. if n in selected else 0.)
                               for n,p in e.active.items())
                e.update(lambda m:objective(active),gradient_ram_bytes=2<<20)
                skipped=active[1]
                weights=e.active[skipped].detach().clone()
                moments=e.opt.read(skipped)
                clock=e.opt.count[skipped]
                r=e.update(lambda m:objective([active[0]]),gradient_ram_bytes=2<<20)
                self.assertIn(skipped,r["update"]["skipped_zero_gradient"])
                self.assertTrue(torch.equal(weights,e.active[skipped]))
                self.assertEqual(clock,e.opt.count[skipped])
                self.assertTrue(all(torch.equal(a,b) for a,b in zip(moments,e.opt.read(skipped))))
            finally:e.close()

    def test_worker_pin_and_partial_step_accounting(self):
        from experiments.vincent_unified.native_autonomous_worker import _bind_worker_config, _committed_steps
        cfg={"plan":{"parent":PARENT,"tokenizer":PLAN},"tokenizer_sha256":PLAN,"rows":{}}
        self.assertEqual(_bind_worker_config(cfg,PARENT),(cfg["plan"],{}))
        with self.assertRaisesRegex(ValueError,"worker_parent_manifest"):
            _bind_worker_config(cfg,PLAN)
        with self.assertRaisesRegex(ValueError,"worker_tokenizer_binding"):
            _bind_worker_config(dict(cfg,tokenizer_sha256=PARENT),PARENT)
        self.assertEqual(_committed_steps({"completed":[{"step":4}],"current":{"step":2}}),6)
        self.assertEqual(_committed_steps({"completed":[{"step":4}],"current":None}),4)

    def test_snapshot_exact_continuation_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            e,b,clean=engine(root),engine(root),engine(root)
            try:
                x,y=stress(2,8)
                ref=baseline(e,PARENT)
                parent_logits=clean.model(x)["logits"].detach().clone()
                configure(e,"contextual")
                e.update(lambda m:e.adapter_objective(x,y),gradient_ram_bytes=2<<20)
                dest=root/"adapter.snapshot"
                receipt=save(e,ref,PARENT,PLAN,e.steps,dest,max_bytes=BUDGET)
                configure(b,"contextual")
                self.assertEqual(restore(b,ref,PARENT,PLAN,dest,receipt["sha256"],max_bytes=BUDGET),1)
                self.assertEqual(e.opt.count,b.opt.count)
                self.assertEqual(tensors(e.opt.items()),tensors(b.opt.items()))
                self.assertTrue(torch.equal(e.model(x)["logits"],b.model(x)["logits"]))
                for obj in (e,b):
                    obj.update(lambda m:obj.adapter_objective(x,y),gradient_ram_bytes=2<<20)
                self.assertEqual(tensors(e.opt.params.items()),tensors(b.opt.params.items()))
                self.assertEqual(tensors(e.opt.items()),tensors(b.opt.items()))
                self.assertTrue(torch.equal(parent_logits,clean.model(x)["logits"]))
                self.assertNotEqual(tensors(e.opt.params.items()),tensors(clean.opt.params.items()))
                # An arm with the same tensor shapes but wrong mode must not restore.
                configure(clean,"static")
                with self.assertRaises((ValueError,RuntimeError)):
                    restore(clean,ref,PARENT,PLAN,dest,receipt["sha256"],max_bytes=BUDGET)
            finally:
                for obj in (e,b,clean):obj.close()

    def test_bounded_controller_matched_arms_and_persisted_receipts(self):
        rows={part:[dict(id=part,semantic=part+":fixture",ids=[i,1],labels=[-100,1])]
              for i,part in enumerate(("train","dev","retention"),2)}
        args=dict(parent=PARENT,source=PLAN,tokenizer="c"*64,seed=1,
                  arms=[dict(adapter_weights="static",lr=.001),dict(adapter_weights="contextual",lr=.001)],
                  steps=1,max_ticks=4,max_bytes=BUDGET,context=8,vocab=32,eos=1,
                  generation_limit=2,adapter_parameter_budget=PARAMS)
        with self.assertRaises((ValueError,RuntimeError)):
            bind_plan(rows,**{**args,"arms":[args["arms"][0],dict(adapter_weights="contextual",lr=.002)]})
        plan,bound=bind_plan(rows,**args)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            c=NativeResearch(root,plan,bound,lambda lr:engine(root,lr),lambda:None)
            first=c.run(1)
            self.assertEqual(first["current"]["step"],1)
            c=NativeResearch(root,plan,bound,lambda lr:engine(root,lr),lambda:None)
            done=c.run(3)
            self.assertEqual(done["status"],"COMPLETE")
            self.assertEqual([v["step"] for v in done["completed"]],[1,1])
            self.assertEqual([v["arm"] for v in done["completed"]],[0,1])
            self.assertEqual(len(list(root.glob("*.snapshot"))),2)
            self.assertEqual(done["growth"]["reason"],"ADAPTER_MATCHED_EVALUATION_REVIEW_REQUIRED")
            self.assertFalse(done["growth"]["promotion_allowed"])
            self.assertTrue(all("retention_after" in v and "dev_after" in v for v in done["completed"]))
            self.assertTrue(all("overlay_ablation_loss_gain" in v["dev_after"] and
                                len(v["dev_after"]["exact_outcomes"])==1 for v in done["completed"]))
            # Independently signed acceptance is reviewed by the existing
            # native scorecard, not inferred from the development metrics.
            from test_native_coding_eval import fixture, signed_receipts, verify_receipt, verify_admission
            from experiments.vincent_unified.native_coding_eval import build_coding_campaign, authorize_coding_campaign, digest
            import copy
            source=fixture()
            tasks=copy.deepcopy(source["tasks"])
            for task in source["tasks"]:
                if task["split"]=="acceptance":
                    extra=dict(task)
                    extra["task_id"]+=":distinct"
                    for k in ("item_sha256","prompt_sha256","source_sha256"):
                        extra[k]=digest([task[k],"distinct"])
                    tasks.append(extra)
            comparisons={}
            for key, parent in (("parent",PARENT),("static",done["completed"][0]["checkpoint"]["sha256"])):
                manifest=build_coding_campaign(
                    source_commit=source["source_commit"],parent_checkpoint_sha256=parent,
                    candidate_checkpoint_sha256=done["completed"][1]["checkpoint"]["sha256"],
                    tokenizer_sha256=plan["tokenizer"],dataset_manifest_sha256=source["dataset_manifest_sha256"],
                    contamination_report_sha256=source["contamination_report_sha256"],
                    runner_image_sha256=source["runner_image_sha256"], evaluator_id=source["evaluator_id"],
                    tasks=tasks,seeds=source["seeds"],limits=source["limits"],admission=source["admission"])
                manifest=authorize_coding_campaign(manifest,"fixture-owner-signature",verify_admission=verify_admission)
                base,candidate=signed_receipts(manifest)
                comparisons[key]=dict(manifest=manifest,baseline=base,candidate=candidate)
            self.assertEqual(c.review_adapter_candidate(comparisons)["status"],"HOLD")
            args=dict(verify_receipt=verify_receipt,verify_admission=verify_admission)
            review=c.review_adapter_candidate(comparisons,**args)
            self.assertEqual(review["status"],"REVIEW_REQUIRED")
            self.assertEqual(review["comparisons"]["static"]["task_wins"],8)
            self.assertFalse(review["promotion_allowed"])
            broken=copy.deepcopy(comparisons)
            broken["static"]["candidate"][0]["payload"]["checkpoint_sha256"]="f"*64
            self.assertEqual(c.review_adapter_candidate(broken,**args)["status"],"HOLD")
            replay=NativeResearch(root,plan,bound,lambda lr:self.fail("duplicate engine"),lambda:None)
            self.assertEqual(replay.run(1)["status"],"COMPLETE")

if __name__=="__main__":
    unittest.main()
