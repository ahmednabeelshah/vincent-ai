"""Offline contracts for the Codex native dispatch caller, run on real native classes with stand-in weights.

The fixture is the repository's own 27 bank, 56 block VincentNativeLM at 3 percent scale with random weights and an int8 quantized
body, so the restore and promotion code paths are the real ones. Counts at that scale differ from the real parent, which is why the
production constants are asserted to FAIL here. Nothing below says anything about parent quality or about the real counts.
"""
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from experiments.vincent_unified import codex_native_logic as L
from experiments.vincent_unified import make_codex_notebook as G

ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK = "notebooks/research/cpu_codex_native_dispatch_diagnostic.py"
PRIVATE_LIKE = {"GITHUB_ACTIONS": "false", "VINCENT_CPU_PROFILE": "local-contract-test"}
_CACHE = {}


def native_fixture():
    """(expanded checkpoint dir, tokenizer, fixture inventory). Built once per process."""
    if "ckpt" not in _CACHE:
        from experiments.v9b_engine.workload import fixture
        from experiments.v9b_r3 import cpu_inference_bench as bench
        from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint
        torch.set_num_threads(2)
        model, info = fixture(0.03, 261217)
        model.eval()
        tok = bench.bench_tokenizer()
        out = Path(tempfile.mkdtemp(prefix="codex-caller-")) / "ckpt"
        save_vincent_checkpoint(model, tok, out)
        _CACHE.update(ckpt=out, tok=tok, info=info)
    return _CACHE["ckpt"], _CACHE["tok"], _CACHE["info"]


def restored():
    from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
    ckpt, tok, _ = native_fixture()
    model, tok2, _ = restore_expanded_checkpoint(ckpt)
    return model, tok2


def blocks_of(m):
    from vincent.neural_fusion.expanded_fusion import PeerBlockBank
    return sum(len(p.blocks) for _, p in m.iter_peers() if isinstance(p, PeerBlockBank))


def run_notebook(env_extra, edit=lambda t: t):
    text = edit((ROOT / NOTEBOOK).read_text())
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
        exec(compile(body, NOTEBOOK, "exec"), ns)
    finally:
        os.chdir(cwd)
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    return json.loads(exits[0])


class Vendored(unittest.TestCase):
    def test_vendored_bytes_match_lock_and_the_reviewed_codex_blob(self):
        lock = json.loads((ROOT / "experiments/vincent_unified/codex_native_diagnostic.lock.json").read_text())
        data = (ROOT / lock["file"]).read_bytes()
        self.assertTrue(lock["byte_identical_copy"])
        self.assertEqual(L.blob_sha1(data), lock["git_blob_sha1"])
        self.assertEqual(hashlib.sha256(data).hexdigest(), lock["sha256"])
        self.assertEqual((L.DIAGNOSTIC_BLOB_SHA1, L.DIAGNOSTIC_SHA256), (lock["git_blob_sha1"], lock["sha256"]))
        self.assertEqual(lock["source"]["commit"], "e15b41879a89d73a1938bf409f67b4f3b696b835")
        self.assertEqual(lock["parameter_semantics"]["promoted"]["total"], 617426443)

    def test_tampered_vendored_bytes_are_refused(self):
        real = L.DIAGNOSTIC_FILE.read_bytes()
        with mock.patch.object(Path, "read_bytes", lambda self: real + b"\n#" if self == L.DIAGNOSTIC_FILE else real):
            with self.assertRaises(ValueError):
                L.load_diagnostic()

    def test_vendored_module_is_read_only_and_has_no_optimizer(self):
        text = L.DIAGNOSTIC_FILE.read_text()
        self.assertNotIn(".step(", text)
        self.assertNotIn("torch.optim", text)
        self.assertIn("optimizer_steps=0", text)
        self.assertIn("promotion_allowed=False", text)


class LoaderSemantics(unittest.TestCase):
    def test_restore_keeps_the_int8_body_as_buffers_and_promotion_adds_parameters(self):
        model, _ = restored()
        base = L.restored_inventory(model, blocks_of)
        self.assertEqual((base["peers"], base["blocks"]), (27, 56))
        buffers = sum(b.numel() for b in model.buffers())
        self.assertGreater(buffers, 0)
        from experiments.vincent_b.convert import promote_disposable
        report = promote_disposable(model)
        self.assertEqual(report["existing"], base["parameters"])
        self.assertEqual(report["total"], base["parameters"] + report["added"])
        self.assertGreater(len(list(model.parameters())), base["tensors"])
        self.assertFalse(any(n.endswith(("_q", "_scale")) for n, _ in model.named_buffers()))

    def test_generic_checkpoint_loader_cannot_open_an_expanded_checkpoint(self):
        """Documents why only restore_expanded_checkpoint is correct for the parent (56 installed blocks)."""
        from vincent.neural_fusion.vincent_native.architecture import load_vincent_checkpoint
        ckpt, _, _ = native_fixture()
        with self.assertRaises(RuntimeError):
            load_vincent_checkpoint(ckpt)

    def test_production_constants_fail_closed_on_the_standin_and_pass_with_its_own_counts(self):
        model, _ = restored()
        with self.assertRaises(ValueError):
            L.check_restored(model, blocks_of)
        own = L.restored_inventory(model, blocks_of)
        self.assertEqual(L.check_restored(model, blocks_of, expect=own), own)
        from experiments.vincent_b.convert import promote_disposable
        probe = copy.deepcopy(model)
        with self.assertRaises(ValueError):
            L.promote_checked(probe, promote_disposable)

    def test_promote_checked_freezes_the_disposable_graph_and_returns_real_counts(self):
        from experiments.vincent_b.convert import promote_disposable
        model, _ = restored()
        own = L.restored_inventory(model, blocks_of)
        probe = copy.deepcopy(model)
        rep = promote_disposable(probe)
        expect = dict(existing=rep["existing"], added=rep["added"], added_tensors=rep["added_tensors"], total=rep["total"],
                      tensors=len(list(probe.parameters())))
        done = L.promote_checked(model, promote_disposable, expect=expect)
        self.assertEqual(done, expect)
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        self.assertEqual(own["parameters"], rep["existing"])


class Rows(unittest.TestCase):
    def test_rows_are_causal_verified_deterministic_and_in_range(self):
        diag = L.load_diagnostic()
        _, tok, _ = native_fixture()
        a, sa = L.build_rows(tok, diag, tok.vocab_size, 2, 140)
        b, sb = L.build_rows(tok, diag, tok.vocab_size, 2, 140)
        self.assertEqual(sa, sb)
        self.assertEqual(sa["rows"], len(a))
        self.assertGreaterEqual(len(sa["families"]), 10)
        for r, s in zip(a, b):
            self.assertTrue(torch.equal(r.prompt_ids, s.prompt_ids) and r.target_token == s.target_token)
        for r in a:
            self.assertEqual((r.prompt_ids.dtype, r.prompt_ids.shape[0]), (torch.long, 1))
            self.assertTrue(1 <= r.prompt_ids.shape[1] <= 140)
            self.assertTrue(0 <= r.target_token < tok.vocab_size)
            self.assertIs(type(r.target_token), int)

    def test_each_target_is_the_next_token_of_a_verified_oracle_response(self):
        from vincent.learning_core.encoding import Encoder
        from experiments.vincent_unified import unified_native as U
        diag = L.load_diagnostic()
        _, tok, _ = native_fixture()
        rows, _ = L.build_rows(tok, diag, tok.vocab_size, 1, 140, positions=1)
        enc = Encoder(tok, "bpe", "direct", max_len=140)
        firsts = set()
        for t in U.build_panel(1):
            ex = enc.example(t)
            if ex:
                firsts.add((tuple(ex["input_ids"][:ex["prompt_tokens"]]), ex["input_ids"][ex["prompt_tokens"]]))
        got = {(tuple(r.prompt_ids[0].tolist()), r.target_token) for r in rows}
        self.assertEqual(got, firsts)

    def test_rows_exclude_training_tasks(self):
        from experiments.vincent_unified import unified_native as U
        train = {t.sid for t in U.build_train(400, 1)}
        self.assertFalse({t.sid for t in U.build_panel(3)} & train)


class Diagnostic(unittest.TestCase):
    def promoted(self):
        from experiments.vincent_b.convert import promote_disposable
        model, tok = restored()
        probe = copy.deepcopy(model)
        rep = promote_disposable(probe)
        expect = dict(existing=rep["existing"], added=rep["added"], added_tensors=rep["added_tensors"], total=rep["total"],
                      tensors=len(list(probe.parameters())))
        L.promote_checked(model, promote_disposable, expect=expect)
        return model, tok

    def test_standin_end_to_end_is_read_only_with_zero_steps(self):
        diag = L.load_diagnostic()
        model, tok = self.promoted()
        rows, summary = L.build_rows(tok, diag, model.vocab_size, 1, 140, positions=1)
        cfg = dict(L.DEFAULTS, k=2, counterfactual_layers=2)
        before = diag._identity(model)
        out = L.sanitize(diag.diagnose_bank_dispatch(model, rows[:6], **L.diagnostic_kwargs(model, cfg, lambda: None)))
        self.assertEqual(diag._identity(model), before)
        self.assertEqual((out["optimizer_steps"], out["remote_bytes_written"]), (0, 0))
        self.assertFalse(out["promotion_allowed"] or out["actual_model_claim_allowed"])
        self.assertTrue(out["diagnostic_only"] and out["parent_tensor_bytes_unchanged"])
        self.assertEqual((out["bank_count"], out["expansion_blocks"]), (27, 56))
        self.assertEqual(len(out["banks"]), 27)
        self.assertEqual(out["rows"], 6)
        self.assertIn("valid_dispatch_evidence", out)
        json.dumps(out, allow_nan=False)

    def test_private_entry_refuses_the_standin_inventory_and_public_runners(self):
        diag = L.load_diagnostic()
        model, tok = self.promoted()
        rows, _ = L.build_rows(tok, diag, model.vocab_size, 1, 140, positions=1)
        ident = "a" * 64
        env = {"GITHUB_ACTIONS": "", "VINCENT_CPU_PROFILE": ""}
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(ValueError, "unexpected full native inventory"):
                diag.run_private_diagnostic(lambda: model, rows[:2], verify_parent_custody=lambda: ident,
                                            expected_parent_identity=ident, k=2)
        with mock.patch.dict(os.environ, {"GITHUB_ACTIONS": "true"}):
            with self.assertRaises(RuntimeError):
                diag.run_private_diagnostic(lambda: model, rows[:2], verify_parent_custody=lambda: ident,
                                            expected_parent_identity=ident, k=2)
        with mock.patch.dict(os.environ, env):
            with self.assertRaisesRegex(RuntimeError, "custody identity mismatch"):
                diag.run_private_diagnostic(lambda: model, rows[:2], verify_parent_custody=lambda: "b" * 64,
                                            expected_parent_identity=ident, k=2)

    def test_custody_callback_reports_the_pinned_manifest_only_while_the_inventory_is_unchanged(self):
        state = {"inv": {"a": 1}}
        check = L.custody_identity(lambda v: dict(state["inv"]), None, "c" * 64, {"a": 1})
        self.assertEqual(check(), "c" * 64)
        state["inv"]["a"] = 2
        self.assertEqual(check(), "0" * 64)

    def test_counterfactual_slots_follow_the_loaded_topology(self):
        model, _ = restored()
        self.assertEqual(L.slots_for(model, 4), [(i, 0) for i in range(min(4, len(model.layers)))])
        self.assertEqual(L.slots_for(model, 99), [(i, 0) for i in range(len(model.layers))])


class Notebook(unittest.TestCase):
    def test_committed_notebook_matches_generator_and_import_closure(self):
        r = subprocess.run([sys.executable, "-m", "experiments.vincent_unified.make_codex_notebook", "--check"], cwd=ROOT,
                           capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT)})
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_the_vendored_file_and_its_lock_are_pinned(self):
        text = (ROOT / NOTEBOOK).read_text()
        pins = json.loads(re.search(r"^PINS=(\{.*\})$", text, re.M).group(1))
        self.assertIn("experiments/vincent_unified/codex_native_diagnostic.py", pins)
        self.assertIn("experiments/vincent_unified/codex_native_diagnostic.lock.json", pins)
        self.assertEqual(pins["experiments/vincent_unified/codex_native_diagnostic.py"], L.DIAGNOSTIC_BLOB_SHA1)
        self.assertIn("experiments/vincent_unified/codex_native_child.py", pins)

    def test_path_format_and_content_satisfy_file_admission(self):
        seg = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")
        for p in (NOTEBOOK, "experiments/vincent_unified/codex_native_child.py"):
            self.assertLessEqual(len(p), 240)
            self.assertTrue(all(seg.match(x) for x in p.split("/")))
            self.assertTrue(p.endswith(".py"))
            self.assertLess((ROOT / p).stat().st_size, 1024 * 1024)
        text = (ROOT / NOTEBOOK).read_text()
        self.assertTrue(text.startswith("# Databricks notebook source"))
        for bad in ("\0", "dbutils.secrets", "requests", ".step(", "torch.optim"):
            self.assertNotIn(bad, text)
        self.assertTrue(os.path.basename(NOTEBOOK).startswith("cpu_"))

    def test_config_is_bounded_and_within_standing_approval_cap(self):
        c = G.SPEC["config"]
        self.assertLessEqual(c["max_seconds"], 14400 - 300)
        self.assertEqual(c, L.DEFAULTS)
        self.assertGreaterEqual(c["k"], 1)

    def test_notebook_refuses_github_actions(self):
        out = run_notebook({"GITHUB_ACTIONS": "true"})
        self.assertTrue(out["status"].endswith("_HOLD_SOURCE_ValueError"), out["status"])
        gate = out["quality_gate"]["result"]
        self.assertFalse(out["promotion_allowed"] or out["quality_claim_allowed"] or gate["actual_model"])
        self.assertEqual(gate["optimizer_steps"], 0)

    def test_tampered_pin_is_refused_before_any_child_runs(self):
        out = run_notebook(PRIVATE_LIKE, edit=lambda t: re.sub(
            r'("experiments/vincent_unified/codex_native_diagnostic.py":")[0-9a-f]{40}', r"\g<1>" + "0" * 40, t))
        self.assertTrue(out["status"].endswith("_HOLD_SOURCE_ValueError"), out["status"])
        self.assertNotIn("child_status", out["quality_gate"]["result"])

    def test_outside_private_runtime_child_fails_closed_and_notebook_reports_it(self):
        out = run_notebook(PRIVATE_LIKE)
        res = out["quality_gate"]["result"]
        self.assertTrue(out["status"].startswith("CODEX_NATIVE_DISPATCH_DIAGNOSTIC_HOLD_"), out["status"])
        self.assertEqual(res["child_status"], "HOLD")
        self.assertEqual(res["child_error_type"], "ValueError")
        self.assertFalse(res["actual_model"] or out["promotion_allowed"])
        self.assertEqual((res["optimizer_steps"], res["remote_bytes_written"]), (0, 0))


if __name__ == "__main__":
    unittest.main()
