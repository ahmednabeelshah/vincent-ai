"""Offline tests for the actual-model learning-core artifacts, run on the stand-in testbed.

The stand-in uses the same VincentNativeLM class and the same tokenizer class as the private parent, so these tests prove
the code path, the exactness of cached-state training and the safety envelope. They say nothing about parent quality.
"""
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch

from experiments.vincent_unified import unified_native as U
from vincent.learning_core import tasks as T
from vincent.learning_core.arch import build_testbed
from vincent.learning_core.encoding import digit_token_ids
from vincent.learning_core.run_arm import get_tokenizer

CFG = dict(per_family=1, n_train=60, n_replay=24, steps=3, bs=16, lr=3e-4, kl=1.0, seeds=[0, 1], max_len=140)
OK = lambda: None


def standin(seed=0):
    tok = get_tokenizer()
    model = build_testbed(tok, digit_token_ids(tok), seed=seed, max_seq_len=160).base
    for p in model.parameters():
        p.requires_grad_(False)
    return tok, model


class Panel(unittest.TestCase):
    def test_panel_balanced_fixed_and_disjoint_from_training(self):
        a, b = U.build_panel(2), U.build_panel(2)
        self.assertEqual([t.sid for t in a], [t.sid for t in b])
        self.assertEqual(len(a), 2 * len(T.FAMILIES))
        self.assertTrue(all(t.split == "test" for t in a))
        train = {t.sid for t in U.build_train(400, 1)}
        self.assertFalse({t.sid for t in a} & train)


class Exactness(unittest.TestCase):
    def test_cached_gradient_equals_full_model_gradient(self):
        tok, model = standin()
        enc = U.encoder(tok, U.CANDIDATE, 140)
        tasks = U.build_train(40, 3)[:4]
        h, y = U.head_feature_rows(model, enc, tasks, OK, batch=4)
        U.readout_parity(model, enc, tasks, h)
        model.lm_head.weight.requires_grad_(True)
        x, labels = enc.batch(tasks)
        model.zero_grad()
        model(x, labels=labels)["ce_loss"].backward()
        full = model.lm_head.weight.grad.clone()
        w = model.lm_head.weight.detach().clone().requires_grad_(True)
        torch.nn.functional.cross_entropy(h @ w.T, y).backward()
        self.assertTrue(torch.allclose(full, w.grad, atol=1e-6, rtol=1e-4))

    def test_training_is_deterministic_and_lowers_loss(self):
        tok, model = standin()
        enc = U.encoder(tok, U.NATIVE, 140)
        h, y = U.head_feature_rows(model, enc, U.build_train(80, 4), OK)
        w0 = model.lm_head.weight.detach().clone()
        a = U.train_head(w0, h, y, steps=25, lr=1e-3, bs=32, seed=5)
        b = U.train_head(w0, h, y, steps=25, lr=1e-3, bs=32, seed=5)
        self.assertTrue(torch.equal(a, b))
        ce = lambda w: float(torch.nn.functional.cross_entropy(h @ w.T, y))
        self.assertLess(ce(a), ce(w0))
        self.assertTrue(torch.equal(model.lm_head.weight, w0))

    def test_kl_term_keeps_head_closer_to_parent(self):
        tok, model = standin()
        enc = U.encoder(tok, U.CANDIDATE, 140)
        h, y = U.head_feature_rows(model, enc, U.build_train(80, 4), OK)
        ref_h, _ = U.head_feature_rows(model, U.encoder(tok, U.NATIVE, 140), U.build_train(30, 9), OK)
        w0 = model.lm_head.weight.detach().clone()
        ref_p = torch.softmax(ref_h @ w0.T, -1)
        free = U.train_head(w0, h, y, steps=40, lr=2e-3, bs=32, seed=1)
        held = U.train_head(w0, h, y, steps=40, lr=2e-3, bs=32, seed=1, ref_h=ref_h, ref_p=ref_p, kl=50.0)
        kl = lambda w: float(torch.nn.functional.kl_div(torch.log_softmax(ref_h @ w.T, -1), ref_p, reduction="batchmean"))
        self.assertLess(kl(held), kl(free))

    def test_head_swap_restores_bytes_even_on_error(self):
        _, model = standin()
        before = model.lm_head.weight.detach().clone()
        with self.assertRaises(RuntimeError):
            with U.head_swapped(model, before + 1.0):
                self.assertFalse(torch.equal(model.lm_head.weight, before))
                raise RuntimeError("boom")
        self.assertTrue(torch.equal(model.lm_head.weight, before))


class EndToEnd(unittest.TestCase):
    def test_baseline_is_read_only_with_zero_steps(self):
        tok, model = standin()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        res = U.run_baseline(model, tok, CFG, OK)
        self.assertEqual(res["optimizer_steps"], 0)
        self.assertEqual(res["panel_n"], len(T.FAMILIES))
        self.assertFalse(res["promotion_allowed"] or res["actual_model_claim_allowed"])
        self.assertEqual(res["remote_bytes_written"], 0)
        self.assertIn("forward_seconds", res["latency"])
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))

    def test_scoped_matched_arms_never_promote_and_restore_parent(self):
        tok, model = standin()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        seen = []
        res = U.run_scoped(model, tok, CFG, OK, seen.append)
        self.assertEqual([d["stage"] for d in seen], ["BASELINE_DONE"] + ["ARM_DONE"] * 4)
        self.assertEqual(seen[-1]["optimizer_steps"], res["optimizer_steps"])
        self.assertEqual(res["optimizer_steps"], 2 * len(CFG["seeds"]) * CFG["steps"])
        self.assertEqual(set(res["arms"]), {"direct", "scratch2"})
        self.assertEqual(set(res["arms"]["direct"]), {"0", "1"})
        self.assertEqual(set(res["decisions"]), {"direct_vs_untrained_parent", "scratch2_vs_untrained_parent", "scratch2_vs_direct"})
        self.assertEqual(res["verdict"], "exploratory_only")
        self.assertFalse(res["promotion_allowed"] or res["actual_model_claim_allowed"])
        self.assertTrue(all(torch.equal(before[k], v) for k, v in model.state_dict().items()))
        for arm in res["arms"].values():
            for row in arm.values():
                self.assertGreater(row["head_delta_norm"], 0.0)

    def test_guard_aborts_before_any_training(self):
        tok, model = standin()
        calls = []

        def guard():
            calls.append(1)
            if len(calls) > 3:
                raise ValueError("resource envelope")
        with self.assertRaises(ValueError):
            U.run_scoped(model, tok, CFG, guard)

    def test_child_refuses_outside_private_runtime_and_still_writes_a_hold_receipt(self):
        from experiments.vincent_unified import unified_native_child as C
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "config.json").write_text(json.dumps(CFG))
            os.environ.pop("GITHUB_ACTIONS", None)
            with self.assertRaises(ValueError):
                C.child(root, "baseline", "0" * 40, time.monotonic() + 60)
            doc = json.loads((root / "baseline.json").read_text())
            self.assertEqual(doc["status"], "HOLD")
            self.assertEqual(doc["optimizer_steps"], 0)
            self.assertFalse(doc["actual_model"] or doc["promotion_allowed"])
            self.assertEqual(doc["remote_bytes_written"], 0)


ROOT = Path(__file__).resolve().parent.parent
PRIVATE_LIKE = {"GITHUB_ACTIONS": "false", "VINCENT_CPU_PROFILE": "local-contract-test"}
NOTEBOOKS = ("notebooks/research/cpu_unified_actual_baseline.py", "notebooks/research/cpu_unified_actual_scoped.py")


def run_notebook(path, env_extra, edit=lambda t: t):
    """Execute the notebook body with a fake dbutils and return the JSON it exits with."""
    text = edit((ROOT / path).read_text())
    body = "\n".join(l for l in text.splitlines() if not l.startswith("# MAGIC") and l != "# Databricks notebook source")
    body = body.replace("dbutils.library.restartPython()", "pass")
    exits = []

    class NB:
        def exit(self, value):
            exits.append(value)
    ns = {"dbutils": type("D", (), {"notebook": NB()})()}
    old = {k: os.environ.get(k) for k in env_extra}
    cwd = os.getcwd()
    try:
        os.environ.update(env_extra)
        os.chdir(ROOT)
        exec(compile(body, path, "exec"), ns)
    finally:
        os.chdir(cwd)
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return json.loads(exits[0])


class Notebooks(unittest.TestCase):
    def test_committed_notebooks_match_generator_and_import_closure(self):
        r = subprocess.run([sys.executable, "-m", "experiments.vincent_unified.make_unified_notebooks", "--check"], cwd=ROOT,
                           capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_paths_and_format_satisfy_file_admission(self):
        seg = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
        for p in NOTEBOOKS + ("experiments/vincent_unified/unified_native_child.py",):
            self.assertLessEqual(len(p), 240)
            self.assertTrue(all(seg.match(x) for x in p.split("/")))
            self.assertTrue(p.endswith(".py"))
            self.assertLess((ROOT / p).stat().st_size, 1024 * 1024)
        for p in NOTEBOOKS:
            text = (ROOT / p).read_text()
            self.assertTrue(text.startswith("# Databricks notebook source"))
            self.assertNotIn("\0", text)
            self.assertNotIn("dbutils.secrets", text)
            self.assertNotIn("requests", text)

    def test_notebooks_refuse_github_actions(self):
        for p in NOTEBOOKS:
            out = run_notebook(p, {"GITHUB_ACTIONS": "true"})
            self.assertTrue(out["status"].endswith("_HOLD_SOURCE_ValueError"), out["status"])
            gate = out["quality_gate"]["result"]
            self.assertFalse(out["promotion_allowed"] or out["quality_claim_allowed"] or gate["actual_model"])
            self.assertEqual(gate["optimizer_steps"], 0)

    def test_tampered_source_pin_is_refused_before_any_child_runs(self):
        for p in NOTEBOOKS:
            out = run_notebook(p, PRIVATE_LIKE, edit=lambda t: re.sub(r'("vincent/learning_core/tasks.py":")[0-9a-f]{40}', r"\g<1>" + "0" * 40, t))
            self.assertTrue(out["status"].endswith("_HOLD_SOURCE_ValueError"), out["status"])
            self.assertNotIn("child_status", out["quality_gate"]["result"])

    def test_outside_private_runtime_child_fails_closed_and_notebook_reports_it(self):
        out = run_notebook(NOTEBOOKS[0], PRIVATE_LIKE)
        res = out["quality_gate"]["result"]
        self.assertTrue(out["status"].startswith("UNIFIED_ACTUAL_BASELINE_HOLD_"), out["status"])
        self.assertEqual(res["child_status"], "HOLD")
        self.assertEqual(res["child_error_type"], "ValueError")
        self.assertFalse(res["actual_model"] or out["promotion_allowed"])
        self.assertEqual((res["optimizer_steps"], res["remote_bytes_written"]), (0, 0))

    def test_scoped_config_is_matched_bounded_and_within_standing_approval_cap(self):
        from experiments.vincent_unified.make_unified_notebooks import SPECS
        for spec in SPECS.values():
            self.assertLessEqual(spec["config"]["max_seconds"], 14400 - 300)
        c = SPECS["scoped"]["config"]
        self.assertGreaterEqual(len(c["seeds"]), 2)
        self.assertEqual(set(c), {"per_family", "n_train", "n_replay", "steps", "bs", "lr", "kl", "seeds", "max_len", "max_seconds"})


if __name__ == "__main__":
    unittest.main()
