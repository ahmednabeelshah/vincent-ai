"""Native controller integration using a completed tiny synthetic journal, not weights."""
import tempfile
import time
import unittest
from pathlib import Path

from experiments.vincent_unified.autonomous_native import NativeResearch, bind_plan, _atomic
from experiments.vincent_unified.growth_controller import digest
from test_vincent_growth_controller import fixture, sign, verify


def fail_factory(*_):
    raise AssertionError("growth proposal must never instantiate or train a model")


class GrowthHook(unittest.TestCase):
    def test_controller_rejects_symlinked_lock_and_journal(self):
        rows = {part: [dict(id=part, semantic=part, ids=[i, 1], labels=[-100, 1])]
                for i, part in enumerate(("train", "dev", "retention"), 2)}
        plan, bound = bind_plan(rows, parent="1"*64, source="2"*64, tokenizer="3"*64,
                                seed=1, arms=[dict(rank=8,lr=.001),dict(rank=16,lr=.001)],
                                steps=8,max_ticks=18,max_bytes=1_000_000,
                                context=8,vocab=32,eos=1,generation_limit=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            controller = NativeResearch(root, plan, bound, fail_factory, lambda: None)
            target = root / "outside"
            target.write_text("do-not-touch", encoding="utf-8")
            (root / "lock").symlink_to(target)
            with self.assertRaisesRegex(ValueError, "NATIVE_CONTROLLER_LOCK_UNSAFE"):
                controller.propose_growth()
            (root / "lock").unlink()
            (root / "journal.json").symlink_to(target)
            with self.assertRaisesRegex(ValueError, "NATIVE_CONTROLLER_JOURNAL_UNSAFE"):
                controller.propose_growth()
            self.assertEqual(target.read_text(encoding="utf-8"), "do-not-touch")

    def test_controller_rejects_group_or_world_accessible_journal(self):
        import os
        rows = {part: [dict(id=part, semantic=part, ids=[i, 1], labels=[-100, 1])]
                for i, part in enumerate(("train", "dev", "retention"), 2)}
        plan, bound = bind_plan(rows, parent="1"*64, source="2"*64, tokenizer="3"*64,
                                seed=1, arms=[dict(rank=8,lr=.001),dict(rank=16,lr=.001)],
                                steps=8,max_ticks=18,max_bytes=1_000_000,
                                context=8,vocab=32,eos=1,generation_limit=2)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            controller = NativeResearch(root, plan, bound, fail_factory, lambda: None)
            controller.journal.write_text('{"plan":"' + controller.pin + '"}', encoding="utf-8")
            os.chmod(controller.journal, 0o644)
            with self.assertRaisesRegex(ValueError, "NATIVE_CONTROLLER_JOURNAL_UNSAFE"):
                controller.propose_growth()

    def test_completed_supervisor_returns_fresh_confirmation_plan(self):
        rows = {part: [dict(id=part, semantic=part, ids=[i, 1], labels=[-100, 1])]
                for i, part in enumerate(("train", "dev", "retention"), 2)}
        plan, bound = bind_plan(rows, parent="1"*64, source="2"*64, tokenizer="3"*64,
                                seed=1, arms=[dict(rank=8,lr=.001),dict(rank=16,lr=.001)],
                                steps=8,max_ticks=18,max_bytes=1_000_000,
                                context=8,vocab=32,eos=1,generation_limit=2)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp).resolve()
            controller=NativeResearch(root,plan,bound,fail_factory,lambda:None)
            self.assertEqual(controller.propose_growth()["reason"],"CAMPAIGN_NOT_COMPLETE")
            journal=dict(plan=controller.pin,ticks=18,current=None,completed=[dict(arm=0),dict(arm=1)],
                         status="COMPLETE",promotion_allowed=False,scientific_admission=False)
            _atomic(controller.journal,journal)
            before=controller.journal.read_bytes()
            self.assertEqual(controller.run(1)["growth"]["reason"],"INDEPENDENT_VERIFIER_UNAVAILABLE")
            e=fixture()
            e.update(campaign=digest(plan),data=plan["data"],issued_at=int(time.time())-1,
                     expires_at=int(time.time())+60)
            result=controller.run(1,growth_evidence=sign(e),verify_growth_evidence=verify)["growth"]
            self.assertEqual(result["status"],"PROPOSE_GROWTH")
            next_plan=result["next_plan"]
            self.assertEqual(next_plan["seed"],4)
            self.assertEqual(next_plan["data"],plan["data"])
            self.assertEqual(next_plan["parent"],plan["parent"])
            self.assertEqual(next_plan["steps"],plan["steps"])
            self.assertEqual(result["next_plan_sha256"],digest(next_plan))
            self.assertFalse(result["execution_allowed"])
            self.assertFalse(result["promotion_allowed"])
            self.assertEqual(before,controller.journal.read_bytes())
            self.assertFalse(list(root.glob("*.snapshot")))


if __name__=="__main__":
    unittest.main()
