"""Public, small random native graph. Never load a corpus or checkpoint."""
import json
from pathlib import Path
import tempfile
from time import perf_counter
import unittest

import torch
from experiments.v9b_engine.optimizer import Adam
from experiments.v9b_engine.resources import memory
from experiments.v9b_engine.workload import fixture, stress, tensors
from experiments.vincent_b.convert import promote_disposable
from experiments.vincent_b.stream import digest
from .engine import Unified
from .snapshot import save, restore


def graph():
    return fixture(.03, 261217)[0]


def objective(i):
    x, y = stress(1, 12, 432+i)
    return lambda model: model(x, labels=y)["loss"]


def state(opt):
    return (tensors(opt.params.items()), tensors(opt.items()), dict(opt.count))


class Contracts(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.d = Path(d.name)

    def engine(self, chunk=4096):
        e = Unified(graph(), self.d, chunk=chunk)
        self.addCleanup(e.close)
        return e

    def test_independent_dense_reference(self):
        e = self.engine()
        m = graph()
        fast = set(dict(m.named_parameters()))
        # Original quantized graph is an independent first step control.
        x, _ = stress(1, 12)
        with torch.no_grad():
            self.assertTrue(torch.equal(m(x)["logits"], e.model(x)["logits"]))
        native = Adam(m)
        self.addCleanup(native.close)
        loss = objective(0)(m)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(m.parameters()), 1., foreach=False)
        native.step(list(native.params))
        m = graph()
        promote_disposable(m)
        ref = Adam(m)
        self.addCleanup(ref.close)
        adaptive = [n for n in ref.params if n not in fast][::7] + ["lm_head.weight"]
        rows = []
        for i, mode in enumerate(("fast", "adaptive", "full", "fast", "full", "adaptive")):
            names = dict(fast=fast, adaptive=set(adaptive), full=set(ref.params))[mode]
            for n, p in ref.params.items():
                p.requires_grad_(n in names)
            active = {n: p for n, p in ref.params.items() if n in names}
            start = perf_counter()
            loss = objective(i)(m)
            loss.backward()
            raw = {n: digest(p.grad) for n, p in active.items()}
            norm = torch.nn.utils.clip_grad_norm_(list(active.values()), 1., foreach=False)
            clipped = {n: digest(p.grad) for n, p in active.items()}
            ref.step(active)
            ref_s = perf_counter()-start
            e.switch(mode, adaptive)
            r = e.update(objective(i), gradient_ram_bytes=(16 << 20) if i % 2 else 0)
            self.assertEqual((float(loss.detach()), raw, float(norm), clipped),
                             (r["loss"], r["raw"], r["update"]["norm"], r["update"]["clipped"]))
            self.assertEqual(state(e.opt), state(ref))
            if i == 0:
                self.assertEqual(tensors(native.params.items()), tensors((n, e.opt.params[n]) for n in native.params))
                self.assertEqual(tensors(native.items()), tensors(e.opt.items()))
            rows.append(dict(mode=mode, active=len(names), ref_s=ref_s,
                             **{k:v for k,v in r.items() if k not in ("raw","update")}))
        print("U_PARITY", json.dumps(dict(rows=rows, memory=memory(), **e.conversion)))

    def test_restore_growth_and_clocks(self):
        e = self.engine()
        e.update(objective(0))
        with torch.no_grad():
            x, _ = stress(2, 14)
            old = e.model(x)["logits"]
            prior = state(e.opt)
            e.expand(8)
            self.assertTrue(torch.equal(old, e.model(x)["logits"]))
            self.assertEqual(prior[1:], state(e.opt)[1:])
        up = "unified_residual_0.up.weight"
        down = "unified_residual_0.down.weight"
        e.switch("adaptive", [up, down, "lm_head.weight"])
        r = e.update(objective(1))
        self.assertTrue(r["update"]["changed"][up])
        self.assertFalse(torch.count_nonzero(e.opt.read(down)[0]))
        for i in (2, 3):
            path = self.d / str(i)
            t = perf_counter()
            pin = save(e, "a"*64, "b"*64, path)
            save_s = perf_counter()-t
            with self.assertRaises(FileExistsError):
                save(e, "a"*64, "b"*64, path)
            rng = torch.rand(10)
            b = self.engine(32768)
            b.expand(8)
            t = perf_counter()
            self.assertEqual(restore(b, "a"*64, "b"*64, path, pin), i)
            print("U_RESTORE", json.dumps(dict(cut=i, bytes=path.stat().st_size, save_s=save_s,
                  restore_s=perf_counter()-t, clocks=len(b.opt.count), mode=b.mode)))
            self.assertTrue(torch.equal(torch.rand(10), rng))
            self.assertEqual(list(e.active), list(b.active))
            self.assertEqual(state(e.opt), state(b.opt))
            for q in (e, b):
                q.switch("full" if i == 2 else "fast")
                q.update(objective(i))
            self.assertEqual(state(e.opt), state(b.opt))
            self.assertTrue(torch.count_nonzero(b.opt.read(down)[0]))
            self.assertEqual(b.opt.count[down], 2)

    def test_extrema(self):
        from .engine import valid_range
        for bad in (float("nan"), float("inf"), -float("inf")):
            self.assertFalse(valid_range(torch.tensor([1., bad, -1.])))
        self.assertFalse(valid_range(torch.tensor([1., -1.]), True))
        self.assertTrue(valid_range(torch.tensor([1., 0.]), True))

    def test_corruption_and_failure_lock(self):
        e = self.engine()
        e.update(objective(0))
        path = self.d/"c"
        pin = save(e, "a"*64, "b"*64, path)
        for parent, plan in (("c", "b"), ("a", "c")):
            with self.assertRaisesRegex(ValueError, "lineage"):
                restore(self.engine(), parent*64, plan*64, path, pin)
        with path.open("ab") as f:
            f.write(b"!")
        b = self.engine()
        with self.assertRaisesRegex(ValueError, "integrity"):
            restore(b, "a"*64, "b"*64, path, pin)
        with self.assertRaises(ValueError):
            b.switch("full")
        with self.assertRaises(ValueError):
            e.switch("adaptive", ["invalid"])
        e.opt.file.seek(e.opt.offset[next(iter(e.active))])
        e.opt.file.write(b"bad!")
        with self.assertRaises(ValueError):
            e.update(objective(1))
        with self.assertRaises(ValueError):
            save(e, "a"*64, "b"*64, self.d/"failed")
