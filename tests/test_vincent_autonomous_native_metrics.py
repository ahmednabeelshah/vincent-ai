"""Task-family metrics in the native autonomous evaluator."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest

import torch

from experiments.vincent_unified.autonomous_native import _measure, _memory_key, NativeResearch, bind_plan


class PredictableModel:
    def eval(self):
        return self

    def __call__(self, ids, labels=None):
        logits=torch.zeros((ids.shape[0],ids.shape[1],16),dtype=torch.float32)
        next_token={10:2,2:1,11:3,3:1}
        for j in range(ids.shape[1]):
            logits[0,j,next_token.get(int(ids[0,j]),1)]=5.0
        return {"loss":torch.tensor(0.5),"logits":logits}


class NativeMetricSlices(unittest.TestCase):
    def test_measure_reports_separate_coding_reasoning_and_retention(self):
        rows=[
            dict(id="c1",semantic="coding:add:1:2",ids=[10,2,1],labels=[-100,2,1]),
            dict(id="r1",semantic="reasoning:mul:2:3",ids=[11,3,1],labels=[-100,3,1]),
            dict(id="t1",semantic="retention:add:3:4",ids=[10,2,1],labels=[-100,2,1]),
        ]
        engine=SimpleNamespace(model=PredictableModel())
        result=_measure(engine,rows,lambda:None,{"generation_limit":2,"eos":1})
        self.assertEqual(result["questions"],3)
        self.assertEqual(result["tokens"],6)
        self.assertEqual(result["teacher_forced_accuracy"],1.0)
        self.assertEqual(result["generated_exact"],1.0)
        self.assertEqual(set(result["by_family"]),{"coding","reasoning","retention"})
        for metrics in result["by_family"].values():
            self.assertEqual(metrics["questions"],1)
            self.assertEqual(metrics["tokens"],2)
            self.assertEqual(metrics["teacher_forced_accuracy"],1.0)
            self.assertEqual(metrics["generated_exact"],1.0)
            self.assertEqual(metrics["loss"],0.5)


class NativeResearchMemory(unittest.TestCase):
    def test_persistent_memory_key_is_stable_and_plan_bound(self):
        plan = {"seed": 20261220, "steps": 4, "candidate": "width"}
        self.assertEqual(_memory_key(plan), _memory_key(dict(plan)))
        self.assertNotEqual(_memory_key(plan), _memory_key({**plan, "steps": 5}))

    def test_completed_plan_is_not_replayed_in_another_campaign_directory(self):
        rows = {
            part: [dict(id=part, semantic=part, ids=[i, 1], labels=[-100, 1])]
            for i, part in enumerate(("train", "dev", "retention"), 2)
        }
        plan, bound = bind_plan(
            rows, parent="a" * 64, source="b" * 64, tokenizer="c" * 64,
            seed=7, arms=[dict(rank=1, lr=0.001), dict(rank=2, lr=0.001)],
            steps=1, max_ticks=4, max_bytes=1_000_000,
            context=8, vocab=32, eos=1, generation_limit=2,
        )
        def forbidden(_lr):
            raise AssertionError("remembered experiment must not instantiate a model")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            memory = base / "memory"
            memory.mkdir(mode=0o700)
            first = base / "campaign-1"
            second = base / "campaign-2"
            first.mkdir(mode=0o700)
            second.mkdir(mode=0o700)
            c1 = NativeResearch(first.resolve(), plan, bound, forbidden, lambda: None,
                               memory_root=memory.resolve())
            c1._record_memory(dict(status="COMPLETE", ticks=4, completed=[]))
            c2 = NativeResearch(second.resolve(), plan, bound, forbidden, lambda: None,
                               memory_root=memory.resolve())
            result = c2.run(1)
            self.assertEqual(result["status"], "RESEARCH_MEMORY_HIT")
            self.assertFalse(result["execution_allowed"])
            self.assertFalse(result["promotion_allowed"])


if __name__=="__main__":
    unittest.main()
