"""Exactness regression for CPU runtime acceleration (tiny real-class models, CPU only)."""
import unittest

import torch

from experiments.v9b_r3.cpu_inference_acceleration import (AblationCache, decode_plan, exact_batch_greedy, fused_dequant,
                                                         fast_restore, single_read_restore, weight_cache)
from experiments.v9b_r3.cpu_inference_bench import (_fill_branch, bench_prompts, bench_tokenizer,
                                                    build_bench_model, probe_batch)
from vincent.neural_fusion.expanded_fusion import PeerBlockBank, install_blocks
from vincent.neural_fusion.paired_checkpoint_eval import batch_greedy
from vincent.neural_fusion.vincent_native.architecture import (CHECKPOINT_SCHEMA, HeterogeneousPeerBranch,
                                                               VincentNativeLM)

SCALE = 0.04


def ids(rows):
    return [r["generated_ids"] for r in rows]


def mixed_model(tok_vocab, seed=7):
    """Tiny graph with every supported block kind, including sequence-mixing Mamba2 and MLA."""
    from vincent.fusion_research.quant_adapters import unified_branch_factory
    peers = [dict(repo=f"t/p{i}", revision="r", kind=k, in_dim=64, mid_dim=48, out_dim=(48 if k == "matrix_proj" else 64))
             for i, k in enumerate(["swiglu_expert", "matrix_proj", "norm_spectral", "swiglu_expert", "matrix_proj", "swiglu_expert"])]
    config = {"schema": CHECKPOINT_SCHEMA, "architecture": "VincentNativeLM", "source_backbone": None,
              "external_model_routing": False, "vocab_size": tok_vocab, "d_model": 32, "num_heads": 4,
              "kv_latent_dim": 16, "num_layers": 2, "max_seq_len": 256, "use_int8_peer_weights": True,
              "top_k": None, "peer_count": 6, "layer_peer_specs": [peers[:3], peers[3:]]}
    torch.manual_seed(seed)
    parent = VincentNativeLM(config)
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, p in parent.iter_peers():
            _fill_branch(p, gen)
    specs = {
        "t/p0": [dict(repo="t/p0", revision="r", kind="mamba2_ssm_block", block_id="m", in_dim=40, mid_dim=12, out_dim=12),
                 dict(repo="t/p0", revision="r", kind="clamped_swiglu_expert", block_id="c", in_dim=40, mid_dim=24, out_dim=40)],
        "t/p3": [dict(repo="t/p3", revision="r", kind="mla_latent_block", block_id="a", in_dim=40, mid_dim=10, out_dim=20),
                 dict(repo="t/p3", revision="r", kind="linear_projection_slice", block_id="s", in_dim=40, mid_dim=16, out_dim=16)],
        "t/p4": [dict(repo="t/p4", revision="r", kind="swiglu_expert", block_id="w", in_dim=40, mid_dim=24, out_dim=40)],
    }
    model = install_blocks(parent, specs, unified_branch_factory)
    with torch.no_grad():
        for _, p in model.iter_peers():
            if isinstance(p, PeerBlockBank):
                for b in p.blocks:
                    _fill_branch(b, gen)
                    for name in ("decay_logits", "skip_d"):
                        if hasattr(b, name):
                            getattr(b, name).copy_(torch.randn(getattr(b, name).shape, generator=gen))
                p.gains.copy_(0.1 + 0.2 * torch.rand(p.gains.shape, generator=gen))
    return model.eval().requires_grad_(False)


class TestCPUInferenceAcceleration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.tok = bench_tokenizer()
        hist, dev = bench_prompts()
        cls.dev = dev
        cls.prompts = [r["prompt"] for r in hist[::23] + dev[::7]]
        cls.model, _ = build_bench_model(scale=SCALE)

    def test_v9b_shape_inventory(self):
        banks = [p for _, p in self.model.iter_peers() if isinstance(p, PeerBlockBank)]
        self.assertEqual(len(self.model.peer_ids), 27)
        self.assertEqual(sum(len(b.blocks) for b in banks), 56)
        self.assertEqual(self.tok.vocab_size, 777)

    def test_tokens_equal_reference_with_full_audit(self):
        ref = batch_greedy(self.model, self.tok, self.prompts, max_new_tokens=12)
        report = {}
        out = exact_batch_greedy(self.model, self.tok, self.prompts, max_new_tokens=12, audit="all", report=report)
        self.assertEqual(ids(out), ids(ref))
        self.assertEqual([r["generated_text"] for r in out], [r["generated_text"] for r in ref])
        self.assertEqual(report["mode"], "incremental")
        self.assertGreater(report["audited_rows"], 0)
        self.assertLess(report["max_abs_deviation"], report["atol"])

    def test_folded_incremental_decode_matches_untouched_reference(self):
        before = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
        ref = batch_greedy(self.model, self.tok, self.prompts[:6], max_new_tokens=6, batch_size=2)
        report = {}
        got = exact_batch_greedy(self.model, self.tok, self.prompts[:6], max_new_tokens=6, batch_size=2,
                                 audit="all", fold_bridges=True, report=report)
        self.assertEqual(ids(got), ids(ref))
        self.assertEqual(report["mode"], "incremental")
        self.assertTrue(report["fold_bridges"])
        self.assertGreater(report["folded_branches"], 0)
        self.assertGreater(report["folded_bytes"], 0)
        self.assertLessEqual(report["max_abs_deviation"], report["atol"])
        self.assertGreater(report["distribution_positions"], 0)
        self.assertGreaterEqual(report["distribution_kl_mean"], 0.0)
        self.assertGreaterEqual(report["distribution_total_variation_mean"], 0.0)
        self.assertLessEqual(report["distribution_total_variation_max"], 1.0)
        self.assertIsNotNone(report["relative_l2_logit_deviation"])
        self.assertEqual(len(report["decode_token_latency_seconds"]), len(report["decode_forward_rows"]))
        self.assertTrue(all(x > 0 for x in report["decode_token_latency_seconds"]))
        self.assertEqual(len(report["prefill_amortized_ttft_seconds"]), len(report["prefill_chunk_rows"]))
        self.assertFalse(any("forward" in m.__dict__ for m in self.model.modules()
                             if isinstance(m, HeterogeneousPeerBranch)))
        after = self.model.state_dict()
        self.assertEqual(list(before), list(after))
        self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))

    def test_exact_cross_bank_subexpression_sharing(self):
        from torch import nn
        from vincent.neural_fusion.bridge_fold import BridgeFolder

        spec = {"repo": "cse/a", "revision": "r1", "kind": "swiglu_expert",
                "in_dim": 128, "mid_dim": 64, "out_dim": 128}
        left = HeterogeneousPeerBranch(spec, 128, use_int8=False)
        right = HeterogeneousPeerBranch({**spec, "repo": "cse/b"}, 128, use_int8=False)
        left.load_peer_tensors({
            "gate_proj.weight": torch.randn(64, 128),
            "up_proj.weight": torch.randn(64, 128),
            "down_proj.weight": torch.randn(128, 64),
        }, seed=71)
        right.load_state_dict(left.state_dict())
        model = nn.Module()
        model.left = left
        model.right = right
        model.eval().requires_grad_(False)
        x = torch.randn(3, 128)
        ref_left, ref_right = left(x), right(x)
        folder = BridgeFolder(model, install=False)
        try:
            info = folder.prepare()
            self.assertEqual(info["duplicate_branch_groups"], 1)
            self.assertEqual(info["duplicate_branch_candidates"], 1)
            self.assertEqual(info["duplicate_matrix_count"], 3)
            self.assertGreater(info["duplicate_matrix_bytes"], 0)
            folder.begin_forward()
            got_left = folder.forward_branch(left, x)
            got_right = folder.forward_branch(right, x)
            self.assertTrue(torch.allclose(got_left, ref_left, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(got_right, ref_right, atol=1e-5, rtol=1e-5))
            self.assertEqual(folder.branch_cse_hits, 1)
            self.assertLess(info["unique_folded_bytes"], info["folded_bytes"])
        finally:
            folder.close()

    def test_lvpa_incremental_matches_reference_and_reduces_cache(self):
        prompts = self.prompts[:6]
        ref = batch_greedy(self.model, self.tok, prompts, max_new_tokens=6, batch_size=2)
        base_report, lvpa_report = {}, {}
        base = exact_batch_greedy(self.model, self.tok, prompts, max_new_tokens=6, batch_size=2,
                                  audit="all", report=base_report)
        got = exact_batch_greedy(self.model, self.tok, prompts, max_new_tokens=6, batch_size=2,
                                 audit="all", lvpa=True, report=lvpa_report)
        self.assertEqual(ids(base), ids(ref))
        self.assertEqual(ids(got), ids(ref))
        self.assertEqual(lvpa_report["mode"], "incremental")
        self.assertTrue(lvpa_report["lvpa"])
        self.assertEqual(lvpa_report["value_cache_mode"], "latent")
        self.assertLess(lvpa_report["kv_cache_bytes"], base_report["kv_cache_bytes"])
        self.assertLessEqual(lvpa_report["max_abs_deviation"], lvpa_report["atol"])

    def test_external_compiler_can_be_reused_across_resumable_chunks(self):
        from vincent.neural_fusion.bridge_fold import BridgeFolder

        prompts = self.prompts[:4]
        reference = batch_greedy(self.model, self.tok, prompts, max_new_tokens=5, batch_size=2)
        folder = BridgeFolder(self.model, install=False)
        try:
            info = folder.prepare()
            folder.compile_report = dict(info)
            self.assertGreater(info["folded_branches"], 0)
            first_report = {}
            first = exact_batch_greedy(
                self.model, self.tok, prompts[:2], max_new_tokens=5, batch_size=2,
                audit="all", fold_bridges=True, operator_compiler=folder,
                close_operator_compiler=False, report=first_report,
            )
            second_report = {}
            second = exact_batch_greedy(
                self.model, self.tok, prompts[2:], max_new_tokens=5, batch_size=2,
                audit="all", fold_bridges=True, lvpa=True, operator_compiler=folder,
                close_operator_compiler=False, report=second_report,
            )
            self.assertTrue(folder.entries, "externally owned compiler must remain open")
            self.assertEqual(ids(first), ids(reference[:2]))
            self.assertEqual(ids(second), ids(reference[2:]))
            self.assertTrue(first_report["fold_bridges"])
            self.assertTrue(second_report["fold_bridges"])
            self.assertGreater(first_report["folded_bytes"], 0)
            self.assertGreater(second_report["folded_bytes"], 0)
        finally:
            folder.close()

    def test_lvpa_combines_with_non_mutating_bridge_folding(self):
        ref = batch_greedy(self.model, self.tok, self.prompts[:4], max_new_tokens=5, batch_size=2)
        report = {}
        got = exact_batch_greedy(self.model, self.tok, self.prompts[:4], max_new_tokens=5, batch_size=2,
                                 audit="all", fold_bridges=True, lvpa=True, report=report)
        self.assertEqual(ids(got), ids(ref))
        self.assertTrue(report["fold_bridges"])
        self.assertTrue(report["lvpa"])
        self.assertLessEqual(report["max_abs_deviation"], report["atol"])

    def test_whole_group_waves(self):
        ref = batch_greedy(self.model, self.tok, self.prompts, max_new_tokens=8, batch_size=3)
        report = {}
        out = exact_batch_greedy(self.model, self.tok, self.prompts, max_new_tokens=8, batch_size=3,
                                 decode_rows=6, prefill_rows=2, report=report)
        self.assertEqual(ids(out), ids(ref))
        self.assertEqual(report["waves"], -(-len(self.prompts) // 6))

    def test_forced_fallback_reproduces_reference(self):
        ref = batch_greedy(self.model, self.tok, self.prompts[:5], max_new_tokens=6)
        report = {}
        out = exact_batch_greedy(self.model, self.tok, self.prompts[:5], max_new_tokens=6, atol=1e9, report=report)
        self.assertEqual(ids(out), ids(ref))
        self.assertEqual(report["fallback_count"], sum(len(r["generated_ids"]) for r in ref))

    def test_sequence_mixing_blocks_keep_state_exact(self):
        model = mixed_model(self.tok.vocab_size)
        kinds = {k for layer in decode_plan(model) for _, ks in layer if ks for k in ks}
        self.assertTrue({"mamba", "mla", "pos"} <= kinds)
        ref = batch_greedy(model, self.tok, self.prompts, max_new_tokens=10)
        report = {}
        out = exact_batch_greedy(model, self.tok, self.prompts, max_new_tokens=10, audit="all", report=report)
        self.assertEqual(ids(out), ids(ref))
        self.assertEqual(report["mode"], "incremental")

    def test_unverified_module_falls_back_to_reference(self):
        from vincent.neural_fusion.expanded_fusion import PeerBlockBank
        model, _ = build_bench_model(scale=SCALE, seed=11)
        banks = [peer for layer in model.layers for peer in layer.peers if isinstance(peer, PeerBlockBank)]
        self.assertTrue(banks, "synthetic V9B fixture must contain an expanded peer bank")
        bank = banks[0]
        old = bank.base

        class Custom(HeterogeneousPeerBranch):
            def forward(self, x):
                return super().forward(x.cumsum(1))

        new = Custom({"repo": old.repo, "revision": old.revision, "kind": old.kind, "in_dim": old.in_dim,
                      "mid_dim": old.mid_dim, "out_dim": old.out_dim}, model.d_model)
        new.load_state_dict(old.state_dict())
        bank.base = new
        report = {}
        out = exact_batch_greedy(model, self.tok, self.prompts[:4], max_new_tokens=5,
                                 fold_bridges=True, report=report)
        self.assertEqual(report["mode"], "reference_fallback")
        self.assertEqual(ids(out), ids(batch_greedy(model, self.tok, self.prompts[:4], max_new_tokens=5)))

    def test_ablation_cache_bitwise_and_non_mutating(self):
        for model in (self.model, mixed_model(self.tok.vocab_size)):
            x, _, _ = probe_batch(self.tok, self.dev, model.max_seq_len)
            gains = [p.gains.detach().clone() for _, p in model.iter_peers() if isinstance(p, PeerBlockBank)]
            with torch.inference_mode():
                cache = AblationCache(model, x)
                self.assertTrue(torch.equal(cache.run()["logits"], model(x)["logits"]))
                for repo in model.peer_ids:
                    got = cache.run(omit_peer=repo)
                    want = model(x, omit_peer=repo)
                    self.assertTrue(torch.equal(got["logits"], want["logits"]), repo)
                    self.assertTrue(torch.equal(got["hidden"], want["hidden"]), repo)
                for _, bank in model.iter_peers():
                    if not isinstance(bank, PeerBlockBank):
                        continue
                    for i in range(len(bank.blocks)):
                        got = cache.run(mute=(bank.repo, i))["logits"]
                        original = bank.gains.detach().clone()
                        bank.gains[i] = 0
                        want = model(x)["logits"]
                        bank.gains.copy_(original)
                        self.assertTrue(torch.equal(got, want), (bank.repo, i))
            after = [p.gains for _, p in model.iter_peers() if isinstance(p, PeerBlockBank)]
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(gains, after)))

    def test_preflight_numba_layer_keeps_pytorch_unperturbed(self):
        import subprocess
        import sys
        try:
            import numba  # noqa: F401
        except ImportError:
            self.skipTest("numba not installed")
        code = (
            "import torch;from experiments.v9b_r3.cpu_runtime import preflight;preflight();import numba;"
            "torch.set_num_threads(1);"
            "from experiments.v9b_r3.cpu_inference_bench import build_bench_model;"
            "from experiments.v9b_r3.cpu_acceleration import rank_kernels;"
            "m,_=build_bench_model(scale=0.04);x=torch.randint(9,700,(3,40));"
            "a=m(x)['logits'];p=torch.tensor([[0.,1.,1.,-2.],[4.,3.,2.,1.]]);t=torch.tensor([2,3]);"
            "[k(p,t) for k in rank_kernels(1).values()];b=m(x)['logits'];"
            "print(numba.threading_layer(),torch.equal(a,b))")
        import os
        env = {k: v for k, v in os.environ.items() if k != "NUMBA_THREADING_LAYER"}  # exercise the default
        for prefix in ("", "import numba;"):  # numba imported after or before preflight
            out = subprocess.run([sys.executable, "-c", prefix + code], capture_output=True, text=True, timeout=600,
                                 env=env)
            self.assertEqual(out.returncode, 0, out.stderr[-2000:])
            self.assertEqual(out.stdout.split()[-2:], ["workqueue", "True"])

    def test_fused_dequant_bitwise(self):
        try:
            import numba  # noqa: F401
            has_numba = True
        except ImportError:
            has_numba = False
        for model in (self.model, mixed_model(self.tok.vocab_size)):
            x, _, _ = probe_batch(self.tok, self.dev, model.max_seq_len)
            with torch.inference_mode():
                want = model(x)["logits"]
                with fused_dequant(model, threads=1) as rep:
                    got = model(x)["logits"]
                    self.assertEqual(rep["enabled"], has_numba)
                self.assertTrue(torch.equal(got, want))
                self.assertTrue(torch.equal(model(x)["logits"], want))

    def test_fused_dequant_training_gradients_bitwise(self):
        from torch.nn import functional as F
        model = mixed_model(self.tok.vocab_size).requires_grad_(True)  # int8 weights stay frozen buffers
        x, _, _ = probe_batch(self.tok, self.dev, model.max_seq_len)
        params = [p for p in model.parameters() if p.requires_grad]

        def step():
            model.zero_grad(set_to_none=True)
            logits = model(x)["logits"]
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1))
            loss.backward()
            return loss.detach().clone(), [None if p.grad is None else p.grad.clone() for p in params]
        model.train()
        try:
            want_loss, want = step()
            with fused_dequant(model, threads=1):
                got_loss, got = step()
        finally:
            model.eval()
        self.assertTrue(torch.equal(want_loss, got_loss))
        self.assertTrue(any(g is not None for g in want))
        for g, h in zip(want, got):
            self.assertEqual(g is None, h is None)
            if g is not None:
                self.assertTrue(torch.equal(g, h))

    def test_weight_cache_bitwise_and_version_safe(self):
        for model in (self.model, mixed_model(self.tok.vocab_size)):
            x, _, _ = probe_batch(self.tok, self.dev, model.max_seq_len)
            prompts = [r["prompt"] for r in self.dev[:5]]
            with torch.inference_mode():
                want = model(x)["logits"]
                ref = batch_greedy(model, self.tok, prompts, max_new_tokens=6, batch_size=2)
            with weight_cache(model, probe=x) as rep:
                self.assertTrue(rep["enabled"] and rep["exact_probe"])
                self.assertGreater(rep["cached_bytes"], 0)
                with torch.inference_mode():
                    self.assertTrue(torch.equal(model(x)["logits"], want))
                    got = exact_batch_greedy(model, self.tok, prompts, max_new_tokens=6, batch_size=2, audit="all")
                    self.assertEqual([r["generated_ids"] for r in got], [r["generated_ids"] for r in ref])
                    cache = AblationCache(model, x)
                    self.assertTrue(torch.equal(cache.run()["logits"], want))
                # An in-place weight edit must never be served stale.
                q = next(b for m in model.modules() if getattr(m, "use_int8", False)
                         for n, b in m.named_buffers(recurse=False) if n.endswith("_q") and b.ndim == 2)
                original = q[0].clone()
                with torch.no_grad():
                    q[0].copy_(torch.where(original < 127, original + 1, original - 1))
                with torch.inference_mode():
                    edited = model(x)["logits"]
                self.assertFalse(torch.equal(edited, want))
            try:
                with torch.inference_mode():
                    uncached_edited = model(x)["logits"]
                self.assertTrue(torch.equal(edited, uncached_edited))
            finally:
                with torch.no_grad():
                    q[0].copy_(original)
            with torch.inference_mode():
                self.assertTrue(torch.equal(model(x)["logits"], want))
            with weight_cache(model, max_bytes=0) as rep:
                self.assertFalse(rep["enabled"])

    def test_private_streamed_restore_matches_synthetic_checkpoint(self):
        import tempfile
        from pathlib import Path
        from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint
        from experiments.v9b_r3.private_checkpoint_restore import restore_streamed

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "checkpoint"
            manifest = save_vincent_checkpoint(
                self.model, self.tok, root, max_shard_bytes=4 * 1024 * 1024
            )
            phases = []
            restored, tokenizer, loaded_manifest = restore_streamed(
                root, phase_hook=phases.append
            )
            self.assertEqual(manifest, loaded_manifest)
            self.assertEqual(tokenizer.sha256(), self.tok.sha256())
            before, after = self.model.state_dict(), restored.state_dict()
            self.assertEqual(list(before), list(after))
            self.assertTrue(all(torch.equal(before[k], after[k]) for k in before))
            self.assertIn("checkpoint_integrity", phases)
            self.assertIn("tensor_completeness", phases)
            self.assertEqual(phases[-1], "restore_complete")

    def test_fast_restore_matches_reference(self):
        try:
            import safetensors.torch  # noqa: F401
        except ImportError:
            self.skipTest("safetensors not installed")
        import tempfile
        from pathlib import Path
        from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
        from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint
        for model in (self.model, mixed_model(self.tok.vocab_size)):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d) / "ckpt"
                manifest = save_vincent_checkpoint(model, self.tok, root, max_shard_bytes=4 * 1024 * 1024)
                ref, _, _ = restore_expanded_checkpoint(root)
                x, _, _ = probe_batch(self.tok, self.dev, model.max_seq_len)
                with torch.inference_mode():
                    want = ref.eval()(x)["logits"]
                fast = fast_restore(root, threads=2)
                for got, tok, got_manifest in (fast[:3], single_read_restore(root)):
                    self.assertEqual(got_manifest, manifest)
                    self.assertEqual(tok.sha256(), self.tok.sha256())
                    self.assertEqual([type(m).__qualname__ for m in ref.modules()], [type(m).__qualname__ for m in got.modules()])
                    a, b = ref.state_dict(), got.state_dict()
                    self.assertEqual(list(a), list(b))
                    self.assertTrue(all(torch.equal(a[k], b[k]) for k in a))
                    for l1, l2 in zip(ref.layers, got.layers):
                        self.assertTrue(torch.equal(l1.attn.rope_cos, l2.attn.rope_cos))
                        self.assertTrue(torch.equal(l1.attn.rope_sin, l2.attn.rope_sin))
                    with torch.inference_mode():
                        self.assertTrue(torch.equal(got.eval()(x)["logits"], want))
                shard = root / sorted(manifest["shard_sha256"])[0]
                raw = bytearray(shard.read_bytes())
                raw[-1] ^= 1
                shard.write_bytes(bytes(raw))
                for restore in (fast_restore, single_read_restore):
                    with self.assertRaises(ValueError):
                        restore(root)


if __name__ == "__main__":
    unittest.main()
