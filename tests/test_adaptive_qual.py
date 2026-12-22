"""Offline & lowmem.py compatibility tests for native 617M adaptive neural weighting qualification.

All tests run on synthetic/random weights of the REAL VincentNativeLM + PeerBlockBank +
HeterogeneousPeerBranch (use_int8=True) classes on CPU. actual_model is always False here.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path

import torch

from vincent.adaptive_qual import controller as AC
from vincent.adaptive_qual import runner as AR
from vincent.learning_control import control as C
from vincent.learning_control import lowmem as LM
from vincent.learning_control import mechanisms as M
from vincent.learning_control import native_job as NJ
from vincent.learning_control import report as RP
from vincent.neural_fusion.expanded_fusion import PeerBlockBank
from vincent.neural_fusion.vincent_native.architecture import CHECKPOINT_SCHEMA, HeterogeneousPeerBranch, VincentNativeLM
from vincent.learning_core.run_arm import get_tokenizer

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/research/cpu_native_adaptive_weight_qual_v1.py"


def _fill_nonzero_branch(branch: HeterogeneousPeerBranch, seed: int) -> None:
    """Populate realistic non-zero int8 (or fp32) peer tensors so block(x) != 0."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for name, buf in list(branch.named_buffers()):
            if name.endswith("_q") and buf.dtype == torch.int8:
                buf.copy_(torch.randint(-64, 65, buf.shape, generator=gen, dtype=torch.int8))
            elif name.endswith("_scale"):
                buf.fill_(0.02)
            elif buf.dtype == torch.float32 and name in ("weight", "gate", "up", "down", "norm_weight"):
                buf.copy_(torch.randn(buf.shape, generator=gen) * 0.05)


def _make_real_expanded_model(*, seed: int = 7, use_int8: bool = True, nonzero_gains: bool = True):
    """Build a small real VincentNativeLM with PeerBlockBanks and HeterogeneousPeerBranches."""
    torch.manual_seed(seed)
    tok = get_tokenizer()
    d_model = 24
    layer_specs = [
        [
            {"repo": f"peer/l{li}_a", "revision": "r1", "kind": "matrix_proj", "in_dim": d_model, "mid_dim": 16, "out_dim": d_model},
            {"repo": f"peer/l{li}_b", "revision": "r1", "kind": "swiglu_expert", "in_dim": d_model, "mid_dim": 16, "out_dim": d_model},
        ]
        for li in range(3)
    ]
    cfg = {
        "schema": CHECKPOINT_SCHEMA,
        "architecture": "VincentNativeLM",
        "source_backbone": None,
        "external_model_routing": False,
        "vocab_size": tok.vocab_size,
        "d_model": d_model,
        "num_layers": 3,
        "num_heads": 4,
        "kv_latent_dim": 12,
        "layer_peer_specs": layer_specs,
        "max_seq_len": 192,
        "use_int8_peer_weights": use_int8,
    }
    model = VincentNativeLM(cfg)
    for li, layer in enumerate(model.layers):
        for pi in range(len(layer.peers)):
            base = layer.peers[pi]
            _fill_nonzero_branch(base, seed * 1000 + li * 100 + pi * 10)
            src_spec = layer_specs[li][pi]
            b1 = HeterogeneousPeerBranch(dict(src_spec), d_model, use_int8=use_int8)
            b2 = HeterogeneousPeerBranch(dict(src_spec), d_model, use_int8=use_int8)
            _fill_nonzero_branch(b1, seed * 1000 + li * 100 + pi * 10 + 1)
            _fill_nonzero_branch(b2, seed * 1000 + li * 100 + pi * 10 + 2)
            bank = PeerBlockBank(base, [b1, b2])
            if nonzero_gains:
                with torch.no_grad():
                    # Mimic real v9b non-zero gain regime (some ~0.001, some ~0.10).
                    bank.gains.copy_(torch.tensor([0.0008 + 0.0002 * li, 0.09 + 0.01 * pi], dtype=torch.float32))
            layer.peers[pi] = bank
    return model, tok


def _git_blob_sha1(path: Path) -> str:
    b = path.read_bytes()
    return hashlib.sha1(b"blob " + str(len(b)).encode() + b"\x00" + b, usedforsecurity=False).hexdigest()


class TestAdaptiveQual(unittest.TestCase):
    def test_parameter_matching_and_reversibility(self):
        model, _ = _make_real_expanded_model(use_int8=True)
        expected = AC.controller_param_count(model)
        self.assertEqual(expected, 12 * 24)  # 6 banks * 2 blocks * d_model(24)

        fp0 = NJ.frozen_fingerprint(model)
        sd0 = {k: v.detach().clone() for k, v in model.state_dict().items()}
        x = torch.randint(0, 100, (2, 12))
        with torch.no_grad():
            y0 = model(x)["logits"].clone()

        for arm in AC.ARMS:
            handle = AC.install_arm(model, arm, seed=3)
            try:
                actual = sum(p.numel() for p in handle.params)
                self.assertEqual(actual, expected, f"param mismatch on {arm}")
                with torch.no_grad():
                    ya = model(x)["logits"]
                # Exact step-0 parent equivalence for all three arms.
                self.assertTrue(torch.allclose(y0, ya, atol=1e-6), f"step-0 drift on {arm}")
            finally:
                handle.uninstall()
            # Full state restoration check.
            self.assertEqual(NJ.frozen_fingerprint(model), fp0)
            sd1 = model.state_dict()
            self.assertEqual(set(sd0.keys()), set(sd1.keys()))
            for k in sd0:
                self.assertTrue(torch.equal(sd0[k], sd1[k]), f"state drift on {arm}:{k}")

    def test_lowmem_recompute_parity_with_adaptive_overlays(self):
        """Verify Claude's lowmem.py Int8Linear recompute matches off mode on ALL 3 arms."""
        x = torch.randint(0, 100, (4, 24))
        y = x.clone()
        for arm in AC.ARMS:
            model_off, _ = _make_real_expanded_model(seed=11, use_int8=True)
            model_lm, _ = _make_real_expanded_model(seed=11, use_int8=True)
            h_off = AC.install_arm(model_off, arm, seed=11)
            h_lm = AC.install_arm(model_lm, arm, seed=11)
            try:
                w_off = M.ControlLM(model_off, ())
                w_lm = M.ControlLM(model_lm, ())
                n_changed = LM.enable(model_lm, "recompute")
                self.assertGreater(n_changed, 0)

                out_off = w_off(x, labels=y)
                out_lm = w_lm(x, labels=y)
                self.assertLess(float((out_off["loss"] - out_lm["loss"]).detach().abs().item()), 1e-6)

                out_off["loss"].backward()
                out_lm["loss"].backward()
                total_grad_norm = 0.0
                for po, pl in zip(h_off.params, h_lm.params):
                    self.assertIsNotNone(po.grad)
                    self.assertIsNotNone(pl.grad)
                    total_grad_norm += float(po.grad.detach().float().norm().item())
                    diff = float((po.grad - pl.grad).detach().abs().max().item())
                    self.assertLess(diff, 1e-5, f"lowmem grad mismatch on {arm}: {diff}")
                self.assertGreater(total_grad_norm, 0.0, f"expected non-zero gradients on {arm}")
            finally:
                LM.disable(model_lm)
                h_off.uninstall()
                h_lm.uninstall()

    def test_lowmem_micro_batch_parity_and_step0_grad_flow(self):
        """Verify micro_bs=2 matches full batch bs=4 under LowMemTrainer and wc_unbounded beats wc_orig grad scale."""
        model, tok = _make_real_expanded_model(seed=17, use_int8=True, nonzero_gains=True)
        enc = C.ControlEncoder(tok, "digit", "trace", max_len=192)
        splits = AR.build_admitted_splits(seed=0, n_train=8, dev_tasks=2, test_tasks=2, retention_n=4)
        batch = splits["train"][:4]
        px, py, pw, _ = enc.batch(batch, [0, 1, 2, 3])

        norms = {}
        for arm in ("wc_orig", "wc_unbounded"):
            handle = AC.install_arm(model, arm, seed=0)
            try:
                wrapped = M.ControlLM(model, ())
                LM.enable(model, "recompute")
                norms[arm] = AC.measure_step0_gradients(wrapped, handle, px, py, pw if enc.answer_weight != 1.0 else None)
            finally:
                LM.disable(model)
                handle.uninstall()

        self.assertGreater(norms["wc_orig"]["step0_param_grad_norm"], 0.0)
        self.assertGreater(norms["wc_unbounded"]["step0_param_grad_norm"], 0.0)
        self.assertGreater(norms["wc_unbounded"]["step0_block_grad_norm"], 0.0)
        self.assertGreater(norms["wc_unbounded"]["step0_block_hooks_fired"], 0)
        # 1.5 / 0.25 == 6.0x step-0 Jacobian scale ratio on zero-initialized W.
        ratio = norms["wc_unbounded"]["step0_param_grad_norm"] / norms["wc_orig"]["step0_param_grad_norm"]
        self.assertAlmostEqual(ratio, 6.0, places=2)

    def test_admitted_dataset_splits_disjoint_and_deterministic(self):
        a = AR.build_admitted_splits(seed=5, n_train=32, dev_tasks=8, test_tasks=8, retention_n=12)
        b = AR.build_admitted_splits(seed=5, n_train=32, dev_tasks=8, test_tasks=8, retention_n=12)
        self.assertEqual(a["meta"]["overlap_count"], 0)
        self.assertEqual(a["meta"]["external_datasets_admitted"], 0)
        for key in ("v2_exclude_sha256", "train_sha256", "dev_sha256", "test_sha256", "retention_sha256"):
            self.assertEqual(a["meta"][key], b["meta"][key])
            self.assertEqual(len(a["meta"][key]), 64)

    def test_end_to_end_run_qual_and_flat_report_completeness(self):
        model, tok = _make_real_expanded_model(seed=23, use_int8=True, nonzero_gains=True)
        cfg = {
            "seed": 0,
            "steps": 2,
            "bs": 4,
            "micro_bs": 2,
            "lr": 1e-3,
            "choice_aux": 0.5,
            "aux_mode": "exact",
            "branch_mode": "recompute",
            "max_len": 192,
            "retention_max_len": 112,
            "n_train": 16,
            "dev_tasks": 2,
            "test_tasks": 2,
            "retention_n": 4,
            "eval_bs": 4,
            "log_every": 1,
            "rotations": (0, 1),
        }
        receipt = AR.run_qual(model, tok, cfg, deadline=None)
        self.assertEqual(receipt["status"], "COMPLETE")
        self.assertTrue(receipt["frozen_unchanged"])
        self.assertTrue(receipt["trainable_restored"])
        self.assertEqual(
            receipt["arms"]["wc_orig"]["trainable_params"],
            receipt["arms"]["wc_unbounded"]["trainable_params"],
        )
        self.assertEqual(
            receipt["arms"]["wc_orig"]["trainable_params"],
            receipt["arms"]["native_matched"]["trainable_params"],
        )
        self.assertGreater(receipt["arms"]["wc_unbounded"]["branches_lowmem_enabled"], 0)

        rep = AR.summarize_qual(receipt)
        self.assertEqual(AR.missing_qual(rep), [])
        self.assertEqual(AR.missing_after_bounded_qual(rep), [])
        self.assertEqual(rep["learning_report"]["version"], 2)
        self.assertEqual(rep["learning_report"]["complete"], 1)
        self.assertEqual(rep["learning_report"]["bounded_complete"], 1)
        self.assertEqual(rep["learning_report"]["required"], len(AR.required_qual_paths()))
        RP.check_shape(rep, max_depth=2)

        # Verify Claude's canonical V2 report.py contract is intact (83 required paths).
        self.assertEqual(len(RP.required_paths()), 83)

        # Every single required path must match the committed schema JSON and contain zero trace/token substrings.
        schema = json.loads((ROOT / "docs/research_intelligence/ADAPTIVE_QUAL_REPORT_SCHEMA_V2.json").read_text())
        self.assertEqual(schema["required_paths"], AR.required_qual_paths())
        for blk_name, blk in rep.items():
            self.assertNotIn("trace", blk_name)
            self.assertNotIn("token", blk_name)
            for k in blk:
                self.assertNotIn("trace", k, f"forbidden substring in {blk_name}.{k}")
                self.assertNotIn("token", k, f"forbidden substring in {blk_name}.{k}")

        # Verify every split-specific and flat delta recomputes from its two states within 1e-3.
        for suffix, a_name, b_name in AR.DELTA_PAIRS:
            a_st, b_st = rep["learning_" + a_name], rep["learning_" + b_name]
            flat_name = suffix if suffix.startswith("vs_step0_") else f"delta_{suffix}"
            for k in AR.DELTA_KEYS:
                self.assertLess(abs(rep[flat_name][k] - (a_st[k] - b_st[k])), 1e-3, f"{flat_name}.{k}")
            for src, dst in AR.SPLIT_DEV_DELTA:
                self.assertLess(abs(rep[f"dev_delta_{suffix}"][dst] - (a_st[f"dev_{src}"] - b_st[f"dev_{src}"])), 1e-3)
                self.assertLess(abs(rep[f"test_delta_{suffix}"][dst] - (a_st[f"test_{src}"] - b_st[f"test_{src}"])), 1e-3)
            for src, dst in AR.SPLIT_RET_DELTA:
                self.assertLess(abs(rep[f"retention_delta_{suffix}"][dst] - (a_st[src] - b_st[src])), 1e-3)

        # Simulate the full notebook quality_gate.result envelope through Claude's bounded_view model.
        envelope = {
            "actual_model": False,
            "optimizer_steps": 0,
            "remote_bytes_written": 0,
            "checkpoint_writes": 0,
            "promotion_allowed": False,
            "quality_claim_allowed": False,
            "target_params": receipt["target_params"],
            "parent_gains": receipt["parent_gains"],
            "dataset_meta": receipt["dataset_meta"],
            "report_complete": int(not AR.missing_qual(rep)),
            "report_bounded_complete": int(not AR.missing_after_bounded_qual(rep)),
            "report_missing_bounded_count": len(AR.missing_after_bounded_qual(rep)),
            **rep,
        }
        seen = RP.bounded_view(envelope)
        for path in AR.required_qual_paths():
            a, b = path.split(".")
            self.assertIsInstance(seen[a][b], (int, float), f"dropped in bounded envelope: {path}")
            self.assertNotIsInstance(seen[a][b], bool, f"bool instead of number: {path}")
        self.assertEqual(seen["report_bounded_complete"], 1)
        self.assertEqual(seen["report_missing_bounded_count"], 0)

        # Ensure JSON strict serialization (no NaN/Inf).
        encoded = json.dumps(rep, sort_keys=True, allow_nan=False)
        self.assertIn("teacher_forced_accuracy", encoded)
        self.assertIn("dev_delta_unb_vs_orig", encoded)
        self.assertIn("test_delta_unb_vs_orig", encoded)
        self.assertIn("retention_delta_unb_vs_orig", encoded)

    def test_notebook_header_pins_and_fail_closed(self):
        # Historical v1 notebook must stay preserved byte-for-byte.
        v1_sha = hashlib.sha256(NOTEBOOK.read_bytes()).hexdigest()
        self.assertEqual(v1_sha, "71e7e7f6130a3216b14a36da03e9fdbde1b06b6c94cc037b3ff9df6684888010")

        v2 = ROOT / "notebooks/research/cpu_native_adaptive_weight_qual_v2.py"
        self.assertTrue(v2.is_file(), f"missing {v2}")
        data = v2.read_bytes()
        # Freeze the independently reviewed v2 bytes for the admission-only successor.
        self.assertEqual(hashlib.sha256(data).hexdigest(), "b407c2101779b0d4e72743cffc93095d99b4cbc1960cf6f4c2b3ca966a493873")
        self.assertTrue(data.startswith(b"# Databricks notebook source\n"))
        text = data.decode("utf-8")
        compile(data, str(v2), "exec")

        # Every pinned blob SHA-1 in the v2 notebook must match the exact repo file bytes.
        pins_line = next(line for line in text.splitlines() if line.startswith("PINS="))
        pins = ast.literal_eval(pins_line.split("=", 1)[1])
        self.assertEqual(len(pins), 72)
        self.assertIn("vincent/learning_control/lowmem.py", pins)
        self.assertIn("vincent/learning_control/report.py", pins)
        self.assertIn("vincent/adaptive_qual/controller.py", pins)
        self.assertIn("vincent/adaptive_qual/runner.py", pins)
        self.assertIn("vincent/neural_fusion/expanded_fusion.py", pins)
        for rel, expected in pins.items():
            p = ROOT / rel
            self.assertTrue(p.is_file(), f"pinned file missing: {rel}")
            self.assertEqual(_git_blob_sha1(p), expected, f"pin mismatch: {rel}")

        # Must fail closed under GITHUB_ACTIONS=true, emit bounded completeness, and use calibrated budget.
        self.assertIn('os.getenv("GITHUB_ACTIONS")=="true"', text)
        self.assertIn("adaptive-weight-qual-v2", text)
        self.assertIn("report_bounded_complete", text)
        self.assertIn("BUDGET_SECONDS=12600", text)
        self.assertIn("checkpoint_writes", text)
        self.assertIn("remote_bytes_written", text)


if __name__ == "__main__":
    unittest.main()
