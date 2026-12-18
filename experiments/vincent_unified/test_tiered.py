"""Synthetic fixtures only. Start through resources.enter before importing."""
import json
import os
from pathlib import Path
import tempfile
import unittest

import torch

from experiments.v9b_engine.resources import memory
from experiments.v9b_engine.workload import digest
from .engine import StreamAdam, Unified
from .snapshot import save, restore
from .test_engine import graph, objective, state
from .tiered import TieredSpool


class StorageTests(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)

    def engine(self, chunk=4096):
        e = Unified(graph(), self.root, chunk=chunk)
        self.addCleanup(e.close)
        return e

    def test_modes_and_restart(self):
        ref, trial = self.engine(), self.engine()
        selected = ["lm_head.weight"] + [n for n in ref.opt.params if n not in ref.fast][::9]
        rows = []
        for i, mode in enumerate(("fast", "adaptive", "full", "adaptive", "fast", "full")):
            ref.switch(mode, selected)
            trial.switch(mode, selected)
            size = sum(p.nbytes for p in trial.active.values())
            budget = (4, 16388, size//8*4, size-4, 0, size)[i]
            a = ref.update(objective(i+30))
            b = trial.update(objective(i+30), gradient_ram_bytes=budget, partial=True)
            expected = "Resident" if budget == size else "TieredSpool" if budget else "GradientSpool"
            self.assertEqual(b["storage"], expected)
            for key in ("loss", "raw", "nonzero", "gradient_bytes", "update"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(state(ref.opt), state(trial.opt))
            rows.append(dict(mode=mode, storage=expected, gradient=size, ram=budget,
                             proof=digest([a["raw"], a["update"], state(ref.opt)])))
            if i == 2:
                path = self.root/"snapshot"
                pin = save(trial, "a"*64, "b"*64, path)
                trial.close()
                trial = self.engine(32768)
                self.assertEqual(restore(trial, "a"*64, "b"*64, path, pin), 3)
                self.assertEqual(state(ref.opt), state(trial.opt))
        print("TIER_MODES", json.dumps(dict(rows=rows, memory=memory())))

    def small(self):
        model = torch.nn.ParameterList([torch.nn.Parameter(torch.ones(n)) for n in (8203, 11)])
        spool = TieredSpool(model, self.root, 16388)
        self.addCleanup(spool.close)
        opt = StreamAdam(model, self.root, chunk=4096)
        self.addCleanup(opt.close)
        return model, spool, opt

    def test_faults(self):
        for fault in ("ram", "disk", "short"):
            m, s, opt = self.small()
            with s.capture():
                sum(p.sum() for p in m).backward()
            self.assertEqual(os.fstat(s.file.fileno()).st_size, s.size-16388)
            self.assertTrue(torch.equal(s.read("0"), torch.ones_like(m[0])))
            if fault == "short":
                s.file.disk.truncate(1)
            else:
                s.file.seek(0 if fault == "ram" else 16388)
                s.file.write(b"bad!")
            with self.assertRaisesRegex(ValueError, "short chunk|gradient integrity"):
                opt.apply(s)
            with self.assertRaisesRegex(ValueError, "discard failed"):
                opt.apply(s)

    def test_rejections(self):
        m, s, _ = self.small()
        for capacity in (True, -4, 0, 7, s.size, (512 << 20)+4):
            with self.assertRaises(ValueError):
                TieredSpool(m, self.root, capacity)
        for cause, message in (("missing", "incomplete"), ("duplicate", "duplicate"),
                               ("nan", "invalid gradient")):
            with self.assertRaisesRegex(ValueError, message):
                with s.capture():
                    if cause == "nan":
                        (m[0].sum()*float("nan")).backward()
                    else:
                        m[0].sum().backward()
                        if cause == "duplicate":
                            m[0].sum().backward()
            self.assertFalse(s.writing)
            m.zero_grad(set_to_none=True)
            m[0].sum().backward()  # stale hook would reject this backward
            self.assertIsNotNone(m[0].grad)
            m.zero_grad(set_to_none=True)
