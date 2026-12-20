"""Task-family metrics in the native autonomous evaluator."""
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest

import torch

from experiments.vincent_unified.autonomous_native import _measure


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


if __name__=="__main__":
    unittest.main()
