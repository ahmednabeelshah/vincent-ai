"""Public native-shaped fixtures only; no checkpoint, corpus or network."""
import json
import tempfile
from pathlib import Path
from time import perf_counter
import unittest
import torch
from experiments.v9b_engine.workload import fixture, stress, tensors
from experiments.v9b_engine.checkpoint import Journal
from experiments.v9b_engine.resources import memory
from .engine import Unified
from .latent_memory import attach
from .native_journal import JournalTrainer
from .curriculum import Record, validate_records, stage, progress, expansion_gate


def bits(a, b):
    return torch.equal(a.detach().contiguous().reshape(-1).view(torch.uint8),
                       b.detach().contiguous().reshape(-1).view(torch.uint8))


def objective(m):
    x, y = stress(1, 12, int(torch.randint(100, 99999, (1,)).item()))
    return m(x, labels=y, memory_enabled=True)["loss"]


def state(e):
    return tensors(e.opt.params.items()), tensors(e.opt.items()), dict(e.opt.count)


class NativeLatent(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.path = Path(d.name)

    def graph(self):
        m, info = fixture(.03, 61691)
        torch.manual_seed(50218)
        return m, info

    def trainer(self):
        m, _ = self.graph()
        attach(m, rank=8, slots=4)
        e = Unified(m, self.path, chunk=4096)
        self.addCleanup(e.close)
        names = tuple(n for n in e.opt.params if n.startswith("unified_memory."))
        self.assertTrue(names and set(names) <= e.fast)
        schedule = [("adaptive", names), ("adaptive", names+("lm_head.weight",)),
                    ("fast", ()), ("full", ())]
        t = JournalTrainer(e, schedule)
        bind = t.binding(parent="a"*64, curriculum="b"*64, source="c"*40, seed=50218)
        return t, bind

    def test_native_opt_in_and_cached_stream(self):
        m, info = self.graph()
        x, y = stress(2, 12)
        m.eval()
        with torch.no_grad():
            before = m(x, labels=y)
            old = tensors(m.state_dict().items())
            mem = attach(m, rank=8, slots=4)
            after = m(x, labels=y)
            enabled = m(x, labels=y, memory_enabled=True)
            for k in ("hidden", "logits", "loss", "ce_loss", "aux_loss"):
                self.assertTrue(bits(before[k], after[k]), k)
                self.assertTrue(bits(before[k], enabled[k]), k)
            self.assertEqual(before["routing_weights"], enabled["routing_weights"])
            self.assertEqual(old, tensors((n, p) for n, p in m.state_dict().items()
                                         if not n.startswith("unified_memory.")))
            self.assertEqual((info["peers"], info["blocks"]), (27, 56))
            h = before["hidden"]
            r, _ = mem.scan(h)
            p, st = mem.scan(h[:, :5])
            q, _ = mem.scan(h[:, 5:], st)
            self.assertTrue(bits(torch.cat((p, q), 1), r))
            altered = h.clone(); altered[:, 5:] += 7
            self.assertTrue(bits(mem.scan(altered)[0][:, :5], r[:, :5]))
            self.assertTrue(bits(mem.scan(h)[0], r))
            self.assertTrue(torch.allclose(mem.scan(h.flip(0))[0], r.flip(0), atol=1e-6, rtol=1e-5))
            # The memory scan alone, not full native generation acceleration.
            bench = h.repeat(1, 4, 1)
            a, b = [], []
            for _ in range(3):
                start = perf_counter()
                ref = [mem.scan(bench[:, :i])[0][:, -1] for i in range(1, bench.shape[1]+1)]
                a.append(perf_counter()-start)
                start = perf_counter()
                cache = None; values = []
                for event in bench.unbind(1):
                    read, cache = mem.step(event, cache); values.append(read)
                b.append(perf_counter()-start)
                self.assertTrue(all(bits(u, v) for u, v in zip(ref, values)))
            print("N_CACHE", json.dumps(dict(peers=27, blocks=56, prefix_events=bench.shape[1],
                context_only=True, repeated_prefix_s=a, incremental_s=b,
                memory_state_elements=sum(t.numel() for t in (cache.fast, cache.slow,
                    cache.occupancy, cache.working)), actual_weights=False, memory=memory())))

    def test_native_journal_mode_continuation(self):
        t, binding = self.trainer()
        e = t.engine
        names = set(n for n in e.opt.params if n.startswith("unified_memory."))
        base = {n: tensors([(n,p)]) for n,p in e.opt.params.items() if n not in names}
        rng = torch.get_rng_state().clone()
        with Journal(self.path/"native-journal", binding) as log:
            self.assertIsNone(t.restore(log))
            r0 = t.update(objective, gradient_ram_bytes=32<<20)
            self.assertEqual(set(r0["raw"]), names)
            self.assertEqual(base, {n: tensors([(n,e.opt.params[n])]) for n in base})
            r1 = t.update(objective)
            self.assertTrue(r1["update"]["changed"]["lm_head.weight"])
            self.assertTrue(r1["update"]["changed"]["unified_memory.output.weight"])
            t.save(log, {"cut": 2})
        cut = state(e)
        saved_rng = torch.get_rng_state().clone()
        expected = []
        for _ in range(2):
            expected.append(t.update(objective, gradient_ram_bytes=32<<20))
        final = state(e)
        final_rng = torch.get_rng_state().clone()
        restored, other = self.trainer()
        self.assertEqual(binding, other)
        with Journal(self.path/"native-journal", binding) as log:
            self.assertEqual(restored.restore(log), {"cut": 2})
            self.assertEqual(state(restored.engine), cut)
            self.assertTrue(bits(torch.get_rng_state(), saved_rng))
            actual = [restored.update(objective, gradient_ram_bytes=32<<20) for _ in range(2)]
            for a, b in zip(expected, actual):
                for key in ("raw", "update", "loss"):
                    self.assertEqual(a[key], b[key])
            self.assertEqual(final, state(restored.engine))
            self.assertTrue(bits(torch.get_rng_state(), final_rng))
            restored.save(log, {"cut": 4})
        self.assertEqual(restored.completed, 4)
        self.assertTrue(all(restored.opt.count[n] == 4 for n in names))
        self.assertEqual(restored.opt.count["lm_head.weight"], 3)
        print("N_JOURNAL", json.dumps(dict(steps=4, cut=2, mode_sequence=[m for m,_ in t.schedule],
            weight_moment_clock_exact=True, rng_exact=True, raw_clipped_exact=True,
            memory_tensors=len(names), full_tensors=len(e.opt.params),
            journal_bytes=sum(p.stat().st_size for p in (self.path/"native-journal").rglob("*") if p.is_file()),
            losses=[r0["loss"],r1["loss"]]+[r["loss"] for r in expected],
            timings=[{k:r[k] for k in ("backward_including_forward_s","optimizer_s","gradient_bytes")}
                     for r in [r0,r1]+expected], actual_weights=False, memory=memory())))

    def test_learning_admission_contract(self):
        rows = [Record("primitive", "1"*64, "2"*64, 1, "x", True, "train"),
                Record("primitive", "3"*64, "4"*64, 1, "y", True, "calibration"),
                Record("composition", "5"*64, "6"*64, 2, "z", True, "heldout")]
        self.assertEqual(stage(rows,1,trace=True),tuple(rows[:1]))
        self.assertFalse(progress({"primitive":24},{"primitive":25}))
        self.assertTrue(progress({"primitive":25},{"primitive":25}))
        with self.assertRaisesRegex(ValueError,"leakage"):
            validate_records(rows+[Record("x","7"*64,"2"*64,2,"z",True,"retention")])
        args=dict(capacity_evidence=True,retained={"a":True,"b":True},
                  parent_correct={"a":True,"b":False},candidate_correct={"a":True,"b":True},
                  matched_budget=True,resource_admitted=True)
        self.assertTrue(expansion_gate(**args))
        args["retained"]["a"]=False
        self.assertFalse(expansion_gate(**args))
