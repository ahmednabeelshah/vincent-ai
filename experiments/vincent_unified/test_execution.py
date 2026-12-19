import json
import tempfile
from time import perf_counter
import unittest

import torch
from experiments.v9b_engine.resources import memory
from experiments.v9b_engine.workload import fixture, stress, tensors
from .engine import Unified
from .execution import rematerialized_loss, tail_prefill


class Execution(unittest.TestCase):
    def test_reentrant_scope(self):
        with tempfile.TemporaryDirectory() as scratch:
            ref, candidate = [Unified(fixture(.03,123)[0],scratch) for _ in range(2)]
            self.addCleanup(ref.close)
            self.addCleanup(candidate.close)
            records = []
            for i,mode in enumerate(("adaptive","fast","full","adaptive")):
                x,y = stress(2,24,181+i)
                names = [n for n in ref.opt.params if n.startswith("layers.1.")]
                if i == 3:
                    names = ["lm_head.weight"]
                for e in (ref,candidate):
                    e.switch(mode,names)
                left = ref.update(lambda m:m(x,labels=y)["loss"])
                right = candidate.update(lambda m:rematerialized_loss(m,x,y))
                for k in ("raw","update","loss"):
                    self.assertEqual(left[k],right[k])
                self.assertEqual(tensors(ref.opt.items()),tensors(candidate.opt.items()))
                self.assertEqual(tensors(ref.opt.params.items()),tensors(candidate.opt.params.items()))
                self.assertEqual(ref.opt.count,candidate.opt.count)
                records.append(dict(mode=mode,n=len(left["raw"]),
                                    dense_s=left["backward_including_forward_s"],
                                    reentrant_s=right["backward_including_forward_s"]))
            print("U_BACKWARD",json.dumps(dict(exact=True,records=records,memory=memory())))

    @torch.inference_mode()
    def test_prefill_screen(self):
        model,_ = fixture(.03, 234)
        model.eval()
        results = []
        for batch,width in ((1,12),(1,193),(2,96),(1,256),(1,511)):
            x,_ = stress(batch,width,716)
            def evaluate(n):
                return tail_prefill(model,x,n) if n else model(x)["logits"][:,-1].clone()
            baseline = evaluate(0)
            for n in (0,1,16,32):
                y = evaluate(n)
                self.assertTrue(torch.isfinite(y).all())
                self.assertEqual(y.shape,baseline.shape)
                results.append(dict(batch=batch,width=width,rows=n,
                                    max_error=float((y-baseline).abs().max()),
                                    exact=torch.equal(baseline.view(torch.int32),y.view(torch.int32)),
                                    argmax=torch.equal(baseline.argmax(-1),y.argmax(-1)),seconds=[]))
            for repeat in range(4):
                group = results[-4:]
                for record in (group if repeat%2==0 else group[::-1]):
                    start = perf_counter()
                    evaluate(record["rows"])
                    record["seconds"].append(perf_counter()-start)
        print("U_PREFILL",json.dumps(dict(screen_only=True,results=results,memory=memory())))
