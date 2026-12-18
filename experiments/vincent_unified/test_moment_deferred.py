"""Check deferred commits across adjacent tensors and at update exit."""
import json
import os
import threading
from unittest.mock import patch

import torch

from experiments.v9b_engine.resources import memory
from experiments.v9b_engine.workload import digest
from experiments.vincent_b.stream import GradientSpool
from .engine import StreamAdam
from .snapshot import restore, save
from .test_engine import objective, state
from . import test_moment_pipeline as base


class Deferred(base.Contracts):
    # Existing failure contracts still apply to the shared writer and join.
    def test_publication_on_failure(self):
        write = os.pwrite
        for fault in (0, 1, 2):
            m = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(n))
                                        for n in (16384, 16385, 32767)])
            opt = StreamAdam(m, self.d, chunk=32768, moment_policy="deferred")
            self.addCleanup(opt.close)
            s = GradientSpool(m, self.d)
            self.addCleanup(s.close)
            with s.capture():
                sum(p.sum() for p in m).backward()
            fail_at = opt.offset[str(fault)] + m[fault].nbytes
            def broken(fd, buf, offset):
                if offset == fail_at:
                    return 0
                return write(fd, buf, offset)
            with patch("experiments.vincent_unified.moment_pipeline.os.pwrite", broken):
                with self.assertRaisesRegex(ValueError, "short variance"):
                    opt.apply(s)
            self.assertTrue(opt.failed)
            self.assertEqual(opt.count, {str(k): 1 for k in range(fault)})
            self.assertEqual(set(opt.hashes), set(opt.count))
            self.assertFalse(any(t.name.startswith("adam-commit") for t in threading.enumerate()))
            with self.assertRaisesRegex(ValueError, "discard failed"):
                opt.apply(s)

    def test_cross_restore(self):
        control, candidate = self.engine("reference", 32768), self.engine("deferred", 32768)
        rows = []
        for i, mode in enumerate(("fast", "full", "adaptive", "full")):
            for e in (control, candidate):
                e.switch(mode, ["lm_head.weight"])
            left, right = [e.update(objective(251+i)) for e in (control, candidate)]
            for key in ("raw", "loss", "update"):
                self.assertEqual(left[key], right[key])
            self.assertEqual(state(control.opt), state(candidate.opt))
            self.assertEqual(control.opt.hashes, candidate.opt.hashes)
            rows.append(dict(mode=mode, policy=candidate.opt.moment_policy,
                             proof=digest([right["update"], state(candidate.opt)])))
            if i in (1, 2):
                path = self.d/str(i)
                pin = save(candidate, "e"*64, "f"*64, path)
                candidate.close()
                candidate = self.engine("reference" if i==1 else "deferred", 65536)
                self.assertEqual(restore(candidate, "e"*64, "f"*64, path, pin), i+1)
                self.assertEqual(state(control.opt), state(candidate.opt))
        print("N_MODES", json.dumps(dict(rows=rows, memory=memory())))
