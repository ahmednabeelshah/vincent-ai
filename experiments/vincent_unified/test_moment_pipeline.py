"""Synthetic contracts, run after CPU resource admission."""
import json
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import torch

from experiments.v9b_engine.resources import memory
from experiments.v9b_engine.workload import digest
from experiments.vincent_b.stream import GradientSpool
from .engine import StreamAdam, Unified
from .snapshot import restore, save
from .test_engine import graph, objective, state


class Contracts(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.d = Path(temp.name)

    def engine(self, policy, chunk=4096):
        e = Unified(graph(), self.d, moment_policy=policy, chunk=chunk)
        self.addCleanup(e.close)
        return e

    def test_resume_modes(self):
        ref, test = self.engine("reference"), self.engine("both")
        rows = []
        for i, mode in enumerate(("full", "fast", "adaptive", "full", "fast")):
            selected = ["lm_head.weight"] + [n for n in ref.active if n.startswith("layers.1.")][::7]
            for e in (ref, test):
                e.switch(mode, selected)
            a, b = [e.update(objective(104+i), gradient_ram_bytes=(32 << 20) if i%2 else 0)
                    for e in (ref, test)]
            for key in ("loss", "raw", "update", "nonzero"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(state(ref.opt), state(test.opt))
            self.assertEqual(ref.opt.hashes, test.opt.hashes)
            rows.append(dict(mode=mode, pairs=test.opt.submitted_pairs, policy=test.opt.moment_policy,
                             proof=digest([b["loss"], b["raw"], b["update"], state(test.opt)])))
            if i in (1, 2):
                self.assertGreater(test.opt.submitted_pairs, 0)
                path = self.d/str(i)
                pin = save(test, "9"*64, "8"*64, path)
                test.close()
                test = self.engine("hash" if i == 1 else "write", 8192 if i == 1 else 16384)
                self.assertEqual(restore(test, "9"*64, "8"*64, path, pin), i+1)
                self.assertEqual(state(test.opt), state(ref.opt))
        self.assertGreater(test.opt.submitted_pairs, 0)
        print("M_MODES", json.dumps(dict(rows=rows, memory=memory())))

    def simple(self, policy="both"):
        m = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(8199))])
        opt = StreamAdam(m, self.d, chunk=4096, moment_policy=policy)
        self.addCleanup(opt.close)
        spool = GradientSpool(m, self.d)
        self.addCleanup(spool.close)
        with spool.capture():
            m[0].sum().backward()
        return opt, spool

    def test_worker_faults(self):
        write = os.pwrite
        for kind in ("mean", "variance", "exception"):
            opt, spool = self.simple()
            def faulty(fd, buf, pos):
                if pos == (8199*4 if kind == "variance" else 0):
                    if kind == "exception":
                        raise OSError("injected write failure")
                    return len(buf)-1
                return write(fd, buf, pos)
            with patch("experiments.vincent_unified.moment_pipeline.os.pwrite", faulty):
                with self.assertRaisesRegex((ValueError, OSError), "short|injected"):
                    opt.apply(spool)
            self.assertFalse(opt.count)
            self.assertFalse(opt.hashes)
            with self.assertRaisesRegex(ValueError, "discard failed"):
                opt.apply(spool)
            self.assertFalse(any(t.name.startswith("adam-commit") for t in threading.enumerate()))

    def test_integrity(self):
        for policy in ("sync", "hash", "write", "both"):
            for target in ("prior", "gradient"):
                opt, spool = self.simple(policy)
                opt.apply(spool)
                f = opt.file if target == "prior" else spool.file
                f.seek(4096*4)
                f.write(b"bad!")
                with self.assertRaisesRegex(ValueError, "integrity"):
                    opt.apply(spool)
                self.assertTrue(opt.failed)
                self.assertEqual(opt.count["0"], 1)

    def test_overlap_and_tail(self):
        from .moment_pipeline import MomentPipeline
        from hashlib import sha256
        opt, spool = self.simple()
        started, release = threading.Event(), threading.Event()
        real = os.pwrite
        def blocked(fd, buf, offset):
            started.set()
            if not release.wait(5):
                raise TimeoutError("missing release")
            return real(fd, buf, offset)
        pipe = MomentPipeline(opt.file, 4096, "both")
        hashes = sha256(), sha256()
        with patch("experiments.vincent_unified.moment_pipeline.os.pwrite", blocked):
            try:
                pipe.put(0, 8199*4, torch.ones(4096), torch.zeros(4096), hashes)
                self.assertTrue(started.wait(3))
                self.assertFalse(pipe.pending.done())
            finally:
                release.set()
                pipe.close()
        opt.apply(spool)
        self.assertEqual(opt.submitted_pairs, 3)
        self.assertEqual(opt.read("0")[0].numel(), 8199)
