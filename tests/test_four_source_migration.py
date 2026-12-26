"""Synthetic unit and integration tests for vincent.four_source_migration.

Uses Python standard library unittest only (zero external dependencies).
NOTE: All tests here use SYNTHETIC fixture checkpoints and mocked HTTP range fetchers.
They verify codec correctness, disjoint allocation, provenance repair, transactional
assembly, integrity verification, and rollback logic. They are NOT receipts of live
Hugging Face weight extraction or native V9B migration.
"""
from __future__ import annotations

import json
import math
import re
import struct
import tempfile
import unittest
from pathlib import Path

from vincent.four_source_migration import (
    APPROVED_SOURCES,
    EXPECTED_COUNTS,
    PARENT_SHA256,
    PRESERVED_SOURCE_REPO,
    PinnedHFExtractor,
    assemble_and_publish,
    build_migration_plan,
    decode_fp8_block_scaled,
    decode_mxfp4_group32,
    decode_tensor,
    dequantize_int8_per_channel,
    encode_float_tensor,
    extract_to_stage,
    parse_safetensors_header,
    quantize_int8_per_channel,
    read_local_tensor,
    repair_config_for_four_sources,
    rollback_candidate,
    run_native_torch_validation,
    sha256_file,
    validate_numerical_finiteness,
    validate_physical_replacement_receipt,
    verify_candidate_checkpoint,
    write_safetensors_file,
)


def _make_remote_safetensors(tensors: dict[str, tuple[list[int], str, bytes]]) -> bytes:
    header = {}
    offset = 0
    for k in sorted(tensors):
        sh, dt, raw = tensors[k]
        header[k] = {"dtype": dt, "shape": sh, "data_offsets": [offset, offset + len(raw)]}
        offset += len(raw)
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    hb += b" " * (-len(hb) % 8)
    payload = b"".join(tensors[k][2] for k in sorted(tensors))
    return struct.pack("<Q", len(hb)) + hb + payload


def _build_mock_fetcher(repo_files: dict[tuple[str, str], dict[str, bytes]]):
    def fetcher(url: str, headers: dict[str, str], timeout: int):
        m = re.match(r"https://huggingface\.co/([^/]+/[^/]+)/resolve/([a-f0-9]{40})/(.+)$", url)
        if not m:
            return 404, {}, b""
        repo, rev, path = m.groups()
        files = repo_files.get((repo, rev))
        if not files or path not in files:
            return 404, {}, b""
        data = files[path]
        rng = headers.get("Range")
        if rng:
            rm = re.match(r"bytes=(\d+)-(\d+)$", rng)
            if not rm:
                return 416, {}, b""
            a, b = int(rm.group(1)), int(rm.group(2))
            if b >= len(data):
                return 416, {}, b""
            return 206, {"content-range": f"bytes {a}-{b}/{len(data)}"}, data[a : b + 1]
        return 200, {}, data

    return fetcher


class TestCodecs(unittest.TestCase):
    def test_bf16_f16_f32_decode_and_roundtrip(self) -> None:
        self.assertEqual(decode_tensor(bytes.fromhex("803f"), "BF16"), [1.0])
        vals = [1.0, -2.5, 0.25, 3.0]
        raw_f32 = encode_float_tensor(vals, "F32")
        self.assertEqual(decode_tensor(raw_f32, "F32"), vals)
        raw_f16 = encode_float_tensor(vals, "F16")
        self.assertEqual(decode_tensor(raw_f16, "F16"), vals)
        raw_bf16 = encode_float_tensor(vals, "BF16")
        self.assertEqual(decode_tensor(raw_bf16, "BF16"), vals)

    def test_fp8_e4m3_and_ue8m0_block_scaled(self) -> None:
        self.assertEqual(decode_tensor(bytes([0x38, 0xB8, 0x01]), "F8_E4M3"), [1.0, -1.0, 2.0 ** -9])
        self.assertEqual(decode_tensor(bytes([127, 128]), "F8_E8M0"), [1.0, 2.0])
        # 32x32 FP8 block with scale exponent 128 (factor 2.0)
        w_raw = bytes([0x38] * (32 * 32))
        s_raw = bytes([128])
        out = decode_fp8_block_scaled(w_raw, "F8_E4M3", [32, 32], [32, 32], 0, s_raw, "F8_E8M0", [1, 1])
        self.assertEqual(len(out), 1024)
        self.assertTrue(all(x == 2.0 for x in out))

    def test_mxfp4_group32_decode(self) -> None:
        # 2 rows, 16 packed bytes/row => 32 logical cols/row; byte 0x21 => (low=1 -> 0.5, high=2 -> 1.0)
        packed = bytes([0x21] * (2 * 16))
        scales = bytes([128, 127])  # row 0 factor 2.0, row 1 factor 1.0
        vals, shape = decode_mxfp4_group32(packed, [2, 32 // 2], scales, [2, 1])
        self.assertEqual(shape, [2, 32])
        self.assertEqual(vals[0], 1.0)
        self.assertEqual(vals[1], 2.0)
        self.assertEqual(vals[32], 0.5)
        self.assertEqual(vals[33], 1.0)

    def test_int8_quant_and_dequant_roundtrip(self) -> None:
        vals = [1.0, -1.0, 0.5, -0.5]
        q_raw, s_raw, s_shape = quantize_int8_per_channel(vals, [2, 2])
        self.assertEqual(s_shape, [2])
        deq = dequantize_int8_per_channel(q_raw, s_raw, [2, 2])
        for a, b in zip(vals, deq):
            self.assertAlmostEqual(a, b, places=2)


class TestEndToEndSyntheticMigration(unittest.TestCase):
    def _create_synthetic_parent(self, root: Path) -> tuple[str, dict]:
        # Synthetic 3-layer, 4-slot fixture covering all 4 approved roles + 1 excluded repo.
        layer_peer_specs = [
            [
                {"repo": PRESERVED_SOURCE_REPO, "revision": APPROVED_SOURCES[PRESERVED_SOURCE_REPO], "kind": "matrix_proj"},
                {"repo": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "revision": "08c8657f02291e11b6f6b63e0e16014f8e748518", "kind": "matrix_proj"},
            ],
            [
                {"repo": "Qwen/Qwen3-VL-235B-A22B-Instruct", "revision": "710c13861be6c466e66de3f484069440b8f31389", "kind": "matrix_proj"},
                {"repo": "moonshotai/Kimi-K3", "revision": "0352df43ab000000000000000000000000000000", "kind": "matrix_proj"},
            ],
        ]
        peer_expansion = {
            PRESERVED_SOURCE_REPO: [{"repo": PRESERVED_SOURCE_REPO, "revision": APPROVED_SOURCES[PRESERVED_SOURCE_REPO], "block_id": "b0"}],
            "deepseek-ai/DeepSeek-V4.1-Flash-1017": [{"repo": "deepseek-ai/DeepSeek-V4.1-Flash-1017", "revision": "08c8657f02291e11b6f6b63e0e16014f8e748518", "block_id": "b1"}],
            "Qwen/Qwen3-VL-235B-A22B-Instruct": [{"repo": "Qwen/Qwen3-VL-235B-A22B-Instruct", "revision": "710c13861be6c466e66de3f484069440b8f31389", "block_id": "b2"}],
            "moonshotai/Kimi-K3": [{"repo": "moonshotai/Kimi-K3", "revision": "0352df43ab000000000000000000000000000000", "block_id": "b3"}],
        }
        tensors: dict[str, tuple[list[int], str, bytes]] = {}
        weight_map: dict[str, str] = {}
        for l_idx, lspecs in enumerate(layer_peer_specs):
            for s_idx in range(len(lspecs)):
                prefix = f"layers.{l_idx}.peers.{s_idx}.base.weight"
                init_vals = [0.25 * ((i % 5) + 1) for i in range(4 * 32)]
                q, s, ss = quantize_int8_per_channel(init_vals, [4, 32])
                tensors[prefix + "_q"] = ([4, 32], "I8", q)
                tensors[prefix + "_scale"] = (ss, "F32", s)
                weight_map[prefix + "_q"] = "model-00001.safetensors"
                weight_map[prefix + "_scale"] = "model-00001.safetensors"
                branch_scale = prefix.rsplit(".", 1)[0] + ".branch_scale"
                tensors[branch_scale] = ([], "F32", struct.pack("<f", 0.25))
                weight_map[branch_scale] = "model-00001.safetensors"
        # Tiny native embed/lm_head so optional torch sanity test can check gradients
        emb = encode_float_tensor([0.1 * ((i % 7) - 3) for i in range(16 * 8)], "F32")
        tensors["embed.weight"] = ([16, 8], "F32", emb)
        tensors["lm_head.weight"] = ([16, 8], "F32", emb)
        weight_map["embed.weight"] = "model-00001.safetensors"
        weight_map["lm_head.weight"] = "model-00001.safetensors"

        shard_sha = write_safetensors_file(root / "model-00001.safetensors", tensors, verify_readback=True)
        cfg = {
            "schema": "vincent-native-heterogeneous-lm-v1",
            "source_backbone": None,
            "vocab_size": 16,
            "d_model": 8,
            "layer_peer_specs": layer_peer_specs,
            "peer_expansion": peer_expansion,
        }
        (root / "config.json").write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True), encoding="utf-8"
        )
        (root / "tokenizer.json").write_text(json.dumps({"vocab": list(range(16))}), encoding="utf-8")
        manifest = {
            "schema": "vincent-native-heterogeneous-lm-v1",
            "source_backbone": None,
            "tensor_count": len(weight_map),
            "shard_sha256": {"model-00001.safetensors": shard_sha},
            "config_sha256": sha256_file(root / "config.json"),
            "index_sha256": sha256_file(root / "model.safetensors.index.json"),
            "tokenizer_file_sha256": sha256_file(root / "tokenizer.json"),
        }
        (root / "provenance_manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        return sha256_file(root / "provenance_manifest.json"), cfg

    def _create_mock_hf_repos(self) -> dict[tuple[str, str], dict[str, bytes]]:
        files: dict[tuple[str, str], dict[str, bytes]] = {}
        # DeepSeek-V4.1-Flash-1214: F32 projection matrix
        ds_repo = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
        ds_rev = APPROVED_SOURCES[ds_repo]
        ds_vals = [float((i % 13) - 6) * 0.5 for i in range(16 * 32)]
        ds_shard = _make_remote_safetensors(
            {"layers.0.attn.q_proj.weight": ([16, 32], "F32", encode_float_tensor(ds_vals, "F32"))}
        )
        files[(ds_repo, ds_rev)] = {
            "model.safetensors.index.json": json.dumps({"weight_map": {"layers.0.attn.q_proj.weight": "model-00001-of-00001.safetensors"}}).encode(),
            "model-00001-of-00001.safetensors": ds_shard,
        }
        # Qwen4-35B-A3B: BF16 projection matrix
        qw_repo = "Qwen/Qwen4-35B-A3B"
        qw_rev = APPROVED_SOURCES[qw_repo]
        qw_vals = [float((i % 11) - 5) * 0.25 for i in range(16 * 32)]
        qw_shard = _make_remote_safetensors(
            {"model.language_model.layers.0.linear_attn.out_proj.weight": ([16, 32], "BF16", encode_float_tensor(qw_vals, "BF16"))}
        )
        files[(qw_repo, qw_rev)] = {
            "model.safetensors.index.json": json.dumps({"weight_map": {"model.language_model.layers.0.linear_attn.out_proj.weight": "model-00001-of-00001.safetensors"}}).encode(),
            "model-00001-of-00001.safetensors": qw_shard,
        }
        # Kimi-K3.1-Pro: MXFP4 packed weight + E8M0 scale
        km_repo = "moonshotai/Kimi-K3.1-Pro"
        km_rev = APPROVED_SOURCES[km_repo]
        km_packed = bytes([0x32] * (16 * 16))
        km_scale = bytes([127] * 16)
        km_shard = _make_remote_safetensors(
            {
                "layers.0.attn.o_proj.weight_packed": ([16, 16], "U8", km_packed),
                "layers.0.attn.o_proj.weight_scale": ([16, 1], "U8", km_scale),
            }
        )
        files[(km_repo, km_rev)] = {
            "model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "layers.0.attn.o_proj.weight_packed": "model-00001-of-00001.safetensors",
                        "layers.0.attn.o_proj.weight_scale": "model-00001-of-00001.safetensors",
                    }
                }
            ).encode(),
            "model-00001-of-00001.safetensors": km_shard,
        }
        # GLM-5.3: preserved (index only needed)
        glm_repo = PRESERVED_SOURCE_REPO
        glm_rev = APPROVED_SOURCES[glm_repo]
        files[(glm_repo, glm_rev)] = {
            "model.safetensors.index.json": json.dumps({"weight_map": {}}).encode(),
        }
        return files

    def test_two_phase_extract_publish_verify_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            parent = base / "parent"
            stage = base / "stage"
            publish = base / "candidate"
            parent_sha, _ = self._create_synthetic_parent(parent)
            mock_files = self._create_mock_hf_repos()
            extractor = PinnedHFExtractor(
                budget_bytes=10 * 1024 * 1024,
                cache_dir=base / "cache",
                fetcher=_build_mock_fetcher(mock_files),
            )

            # Phase A: extract to writable stage
            stage_manifest = extract_to_stage(
                parent, stage, extractor, expected_parent_sha=parent_sha
            )
            self.assertEqual(stage_manifest["status"], "STAGE_COMPLETE_READY_TO_PUBLISH")
            self.assertEqual(stage_manifest["original_checkpoint_writes"], 0)
            self.assertEqual(stage_manifest["plan_summary"]["preserved_slots"], 1)
            self.assertEqual(stage_manifest["plan_summary"]["replaced_slots"], 3)
            self.assertEqual(stage_manifest["plan_summary"]["total_expansion_blocks"], 4)

            prov_check = validate_physical_replacement_receipt(stage_manifest)
            self.assertEqual(prov_check["status"], "PROVENANCE_RECEIPT_VALID")
            self.assertEqual(prov_check["duplicate_slices"], 0)

            # Phase B: assemble and publish atomically
            pub_receipt = assemble_and_publish(
                parent,
                stage,
                publish,
                expected_parent_sha=parent_sha,
                strict_v9b_counts=False,
            )
            self.assertEqual(pub_receipt["status"], "CANDIDATE_INTEGRITY_VERIFIED")
            self.assertTrue(pub_receipt["approved_sources_only"])
            self.assertFalse(pub_receipt["promoted"])

            # Verify numerical finiteness on published candidate
            num_check = validate_numerical_finiteness(publish)
            self.assertEqual(num_check["status"], "NUMERICAL_SAMPLE_OK")
            self.assertEqual(num_check["zero_tensors"], [])

            # Verify parent GLM-5.3 tensor bytes preserved exactly, excluded slot replaced
            c_idx = json.loads((publish / "model.safetensors.index.json").read_text())["weight_map"]
            p_idx = json.loads((parent / "model.safetensors.index.json").read_text())["weight_map"]
            k_glm = "layers.0.peers.0.base.weight_q"
            k_ds = "layers.0.peers.1.base.weight_q"
            self.assertEqual(
                read_local_tensor(parent / p_idx[k_glm], k_glm),
                read_local_tensor(publish / c_idx[k_glm], k_glm),
            )
            self.assertNotEqual(
                read_local_tensor(parent / p_idx[k_ds], k_ds),
                read_local_tensor(publish / c_idx[k_ds], k_ds),
            )

            # Verify torch validation gracefully handles missing torch
            t_res = run_native_torch_validation(publish)
            self.assertIn(t_res["status"], ("TORCH_UNAVAILABLE", "NATIVE_DEPENDENCY_UNAVAILABLE", "NATIVE_RESTORE_FAILED"))

            # Verify rollback removes candidate and leaves parent intact
            rb = rollback_candidate(publish, parent, expected_parent_sha=parent_sha)
            self.assertEqual(rb["status"], "ROLLBACK_COMPLETE")
            self.assertTrue(rb["parent_intact"])
            self.assertFalse(publish.exists())


def _load_standalone_notebook_module():
    """Load the Databricks notebook as a standalone module without importing vincent."""
    import importlib.util

    nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "research" / "cpu_four_source_migration_complete.py"
    spec = importlib.util.spec_from_file_location("standalone_four_source_nb", nb_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestStandaloneNotebookRegression(unittest.TestCase):
    def _build_27_slot_56_exp_synthetic_parent(self, root: Path) -> tuple[str, dict]:
        """Synthetic V9B-topology parent with 27 slots (3x9), 56 expansions, and router weights."""
        orig_repos = [
            PRESERVED_SOURCE_REPO,
            "zai-org/GLM-5",
            "zai-org/GLM-4.7",
            "zai-org/GLM-4.6",
            "deepseek-ai/DeepSeek-V4.1-Flash-1017",
            "deepseek-ai/DeepSeek-V3.2",
            "deepseek-ai/DeepSeek-V3.1",
            "moonshotai/Kimi-K3",
            "moonshotai/Kimi-K2.5",
            "moonshotai/Kimi-K2-Thinking",
            "Qwen/Qwen3-VL-235B-A22B-Instruct",
            "Qwen/Qwen3-235B-A22B-Instruct-2507",
            "Qwen/Qwen3-Coder-480B-A35B-Instruct",
            "MiniMaxAI/MiniMax-M2",
            "MiniMaxAI/MiniMax-M2.1",
            "MiniMaxAI/MiniMax-M2.5",
            "MiniMaxAI/MiniMax-M3",
            "MiniMaxAI/MiniMax-M3.1-Flash",
            "openai/gpt-oss-120b",
            "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16",
            "nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-BF16",
            "mistralai/Devstral-2-123B-Instruct-2512",
            "mistralai/Mistral-Large-3-675B-Instruct-2512",
            "mistralai/Mistral-Large-4-1T-A52B",
            "reflection/Beam-1.0-501B-A23B",
            "Amazon-FMR/Ergo-bf16",
            "meta-models/Muse-Spark-Open-816B-A42B",
        ]
        assert len(orig_repos) == 27
        layer_peer_specs = []
        peer_expansion = {}
        tensors: dict[str, tuple[list[int], str, bytes]] = {}
        weight_map: dict[str, str] = {}
        exp_assigned = 0
        for l_idx in range(3):
            lspecs = []
            # Router weight matches exact peer count per layer (9 x d_model=8)
            rkey = f"layers.{l_idx}.router.weight"
            tensors[rkey] = ([9, 8], "F32", encode_float_tensor([0.1] * (9 * 8), "F32"))
            weight_map[rkey] = "model-00001.safetensors"
            for s_idx in range(9):
                repo = orig_repos[l_idx * 9 + s_idx]
                rev = APPROVED_SOURCES[PRESERVED_SOURCE_REPO] if repo == PRESERVED_SOURCE_REPO else "0000000000000000000000000000000000000001"
                lspecs.append({"repo": repo, "revision": rev, "kind": "matrix_proj"})
                n_exp = 3 if exp_assigned < 56 and s_idx < 2 else 2
                if exp_assigned + n_exp > 56:
                    n_exp = 56 - exp_assigned
                if n_exp > 0:
                    peer_expansion[repo] = [
                        {"repo": repo, "revision": rev, "block_id": f"exp-{l_idx}-{s_idx}-{b}"}
                        for b in range(n_exp)
                    ]
                    exp_assigned += n_exp
                prefix = f"layers.{l_idx}.peers.{s_idx}.base.weight"
                vals = [0.2 * ((i % 7) + 1) for i in range(2 * 32)]
                q, s, ss = quantize_int8_per_channel(vals, [2, 32])
                tensors[prefix + "_q"] = ([2, 32], "I8", q)
                tensors[prefix + "_scale"] = (ss, "F32", s)
                weight_map[prefix + "_q"] = "model-00001.safetensors"
                weight_map[prefix + "_scale"] = "model-00001.safetensors"
                branch_scale = prefix.rsplit(".", 1)[0] + ".branch_scale"
                tensors[branch_scale] = ([], "F32", struct.pack("<f", 0.25))
                weight_map[branch_scale] = "model-00001.safetensors"
            layer_peer_specs.append(lspecs)
        assert exp_assigned == 56

        shard_sha = write_safetensors_file(root / "model-00001.safetensors", tensors, verify_readback=True)
        cfg = {
            "schema": "vincent-native-heterogeneous-lm-v1",
            "source_backbone": None,
            "vocab_size": 16,
            "d_model": 8,
            "layer_peer_specs": layer_peer_specs,
            "peer_expansion": peer_expansion,
        }
        (root / "config.json").write_text(json.dumps(cfg, sort_keys=True), encoding="utf-8")
        (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True), encoding="utf-8")
        (root / "tokenizer.json").write_text(json.dumps({"vocab": list(range(16))}), encoding="utf-8")
        manifest = {
            "schema": "vincent-native-heterogeneous-lm-v1",
            "source_backbone": None,
            "tensor_count": len(weight_map),
            "shard_sha256": {"model-00001.safetensors": shard_sha},
            "config_sha256": sha256_file(root / "config.json"),
            "index_sha256": sha256_file(root / "model.safetensors.index.json"),
            "tokenizer_file_sha256": sha256_file(root / "tokenizer.json"),
        }
        (root / "provenance_manifest.json").write_text(json.dumps(manifest, sort_keys=True), encoding="utf-8")
        return sha256_file(root / "provenance_manifest.json"), cfg

    def _build_large_mock_hf_repos(self) -> dict[tuple[str, str], dict[str, bytes]]:
        files: dict[tuple[str, str], dict[str, bytes]] = {}
        # Enough disjoint rows in each pinned repo for all 26 replaced slots (2 rows each = 52 max rows).
        ds_repo = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
        ds_vals = [float((i % 17) - 8) * 0.25 for i in range(64 * 32)]
        files[(ds_repo, APPROVED_SOURCES[ds_repo])] = {
            "model.safetensors.index.json": json.dumps({"weight_map": {"layers.0.attn.q_proj.weight": "model-00001-of-00001.safetensors"}}).encode(),
            "model-00001-of-00001.safetensors": _make_remote_safetensors(
                {"layers.0.attn.q_proj.weight": ([64, 32], "F32", encode_float_tensor(ds_vals, "F32"))}
            ),
        }
        qw_repo = "Qwen/Qwen4-35B-A3B"
        qw_vals = [float((i % 13) - 6) * 0.5 for i in range(64 * 32)]
        files[(qw_repo, APPROVED_SOURCES[qw_repo])] = {
            "model.safetensors.index.json": json.dumps({"weight_map": {"model.language_model.layers.0.linear_attn.out_proj.weight": "model-00001-of-00001.safetensors"}}).encode(),
            "model-00001-of-00001.safetensors": _make_remote_safetensors(
                {"model.language_model.layers.0.linear_attn.out_proj.weight": ([64, 32], "BF16", encode_float_tensor(qw_vals, "BF16"))}
            ),
        }
        km_repo = "moonshotai/Kimi-K3.1-Pro"
        km_packed = bytes([0x42] * (64 * 16))
        km_scale = bytes([127] * 64)
        files[(km_repo, APPROVED_SOURCES[km_repo])] = {
            "model.safetensors.index.json": json.dumps(
                {
                    "weight_map": {
                        "layers.0.attn.o_proj.weight_packed": "model-00001-of-00001.safetensors",
                        "layers.0.attn.o_proj.weight_scale": "model-00001-of-00001.safetensors",
                    }
                }
            ).encode(),
            "model-00001-of-00001.safetensors": _make_remote_safetensors(
                {
                    "layers.0.attn.o_proj.weight_packed": ([64, 16], "U8", km_packed),
                    "layers.0.attn.o_proj.weight_scale": ([64, 1], "U8", km_scale),
                }
            ),
        }
        glm_repo = PRESERVED_SOURCE_REPO
        glm_vals = [float((i % 19) - 9) * 0.125 for i in range(64 * 32)]
        files[(glm_repo, APPROVED_SOURCES[glm_repo])] = {
            "model.safetensors.index.json": json.dumps({"weight_map": {"model.layers.0.self_attn.q_proj.weight": "model-00001-of-00001.safetensors"}}).encode(),
            "model-00001-of-00001.safetensors": _make_remote_safetensors(
                {"model.layers.0.self_attn.q_proj.weight": ([64, 32], "BF16", encode_float_tensor(glm_vals, "BF16"))}
            ),
        }
        return files

    def test_standalone_full_27_slots_56_expansions_and_cross_job_resume(self) -> None:
        nb = _load_standalone_notebook_module()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            parent = base / "parent"
            stage = base / "durable_stage"
            publish = base / "published_candidate"
            psha, _ = self._build_27_slot_56_exp_synthetic_parent(parent)
            fetcher = _build_mock_fetcher(self._build_large_mock_hf_repos())

            # Dry run
            dry = nb.run_migration(
                mode="dry_run_plan", parent_dir=parent, stage_dir=stage, publish_dir=publish,
                expected_parent_sha=psha, strict_counts=False, fetcher=fetcher,
            )
            self.assertEqual(dry["status"], "DRY_RUN_PLAN_OK")
            self.assertEqual(dry["total_slots"], 27)
            self.assertEqual(dry["preserved_slots"], 1)
            self.assertEqual(dry["replaced_slots"], 26)
            self.assertEqual(dry["total_expansions"], 56)

            # Job 1: stage first 2 replacement slots only (simulates bounded job slice)
            j1 = nb.run_migration(
                mode="extract_only", parent_dir=parent, stage_dir=stage, publish_dir=publish,
                max_slots=2, expected_parent_sha=psha, strict_counts=False, fetcher=fetcher,
            )
            self.assertEqual(j1["status"], "STAGE_IN_PROGRESS_RESUMABLE")
            self.assertEqual(j1["pending_slots"], 24)
            self.assertTrue((stage / "allocator_state.json").is_file())

            # Simulate a crash after the slot receipt but before allocator persistence.
            (stage / "allocator_state.json").unlink()
            # Job 2: resume from durable stage and complete remaining 24 slots
            j2 = nb.run_migration(
                mode="extract_only", parent_dir=parent, stage_dir=stage, publish_dir=publish,
                max_slots=None, expected_parent_sha=psha, strict_counts=False, fetcher=fetcher,
            )
            self.assertEqual(j2["status"], "STAGE_COMPLETE_READY_TO_PUBLISH")
            self.assertEqual(j2["pending_slots"], 0)
            self.assertEqual(j2["total_slots"], 27)
            self.assertEqual(j2["total_expansion_blocks"], 56)
            self.assertEqual(j2["errors"], [])
            # Verify no duplicate source slices across all 26 replaced slots
            seen = set()
            for rec in j2["slot_receipts"]:
                if rec["action"] == "REPLACE":
                    for k, tr in rec["tensor_records"].items():
                        if "source_repo" in tr:
                            self.assertNotEqual(tr["old_sha256"], tr["new_sha256"])
                            sig = (tr["source_repo"], tr["source_key"], tr["row_start"], tr["row_count"], tr["col_start"], tr["col_count"])
                            self.assertNotIn(sig, seen)
                            seen.add(sig)

            # Job 3: decoupled publish_only
            pub = nb.run_migration(
                mode="publish_only", parent_dir=parent, stage_dir=stage, publish_dir=publish,
                expected_parent_sha=psha, strict_counts=False,
            )
            self.assertEqual(pub["status"], "CANDIDATE_INTEGRITY_VERIFIED")
            self.assertEqual(pub["slot_count"], 27)
            self.assertEqual(pub["expansion_block_count"], 56)
            self.assertEqual(pub["router_layers_verified"], 3)
            self.assertTrue(pub["approved_sources_only"])
            self.assertFalse(pub["promoted"])

            # Job 4: verify_only
            ver = nb.run_migration(
                mode="verify_only", parent_dir=parent, stage_dir=stage, publish_dir=publish,
                expected_parent_sha=psha, strict_counts=False,
            )
            self.assertEqual(ver["status"], "CANDIDATE_INTEGRITY_VERIFIED")

            # Verify router mismatch is rejected fail-closed
            bad_cfg_path = publish / "config.json"
            bad_cfg = json.loads(bad_cfg_path.read_text())
            bad_cfg["peer_ids"] = list(reversed(bad_cfg["peer_ids"]))
            bad_cfg_path.write_text(json.dumps(bad_cfg))
            with self.assertRaises(ValueError):
                nb.verify_candidate(publish, psha, strict_counts=False)

            # Job 5: rollback preserves immutable parent
            rb = nb.run_migration(
                mode="rollback", parent_dir=parent, stage_dir=stage, publish_dir=publish,
                expected_parent_sha=psha, strict_counts=False,
            )
            self.assertEqual(rb["status"], "ROLLBACK_COMPLETE")
            self.assertTrue(rb["parent_intact"])

    def test_strict_content_range_and_budget_enforcement(self) -> None:
        nb = _load_standalone_notebook_module()
        repo = "deepseek-ai/DeepSeek-V4.1-Flash-1214"
        rev = APPROVED_SOURCES[repo]

        # Reject HTTP 200 when 206 Range required
        ext_200 = nb.StrictHFExtractor(
            budget_bytes=1024,
            fetcher=lambda u, h, t: (200, {}, b"12345678"),
        )
        with self.assertRaises(ValueError):
            ext_200.fetch_range(repo, rev, "model-00001-of-00001.safetensors", 0, 8)

        # Reject mismatched Content-Range header
        ext_bad_cr = nb.StrictHFExtractor(
            budget_bytes=1024,
            fetcher=lambda u, h, t: (206, {"content-range": "bytes 0-3/100"}, b"12345678"),
        )
        with self.assertRaises(ValueError):
            ext_bad_cr.fetch_range(repo, rev, "model-00001-of-00001.safetensors", 0, 8)

        # Reject disallowed Content-Encoding
        ext_gzip = nb.StrictHFExtractor(
            budget_bytes=1024,
            fetcher=lambda u, h, t: (206, {"content-range": "bytes 0-7/100", "content-encoding": "gzip"}, b"12345678"),
        )
        with self.assertRaises(ValueError):
            ext_gzip.fetch_range(repo, rev, "model-00001-of-00001.safetensors", 0, 8)

        # Reject exceeding download byte budget
        ext_budget = nb.StrictHFExtractor(
            budget_bytes=4,
            fetcher=lambda u, h, t: (206, {"content-range": "bytes 0-7/100"}, b"12345678"),
        )
        with self.assertRaises(RuntimeError):
            ext_budget.fetch_range(repo, rev, "model-00001-of-00001.safetensors", 0, 8)

        # Also verify package-level PinnedHFExtractor enforces Content-Encoding identity
        pkg_ext = PinnedHFExtractor(
            budget_bytes=1024,
            fetcher=lambda u, h, t: (206, {"content-range": "bytes 0-7/100", "content-encoding": "br"}, b"12345678"),
        )
        with self.assertRaises(ValueError):
            pkg_ext._fetch_range(repo, rev, "model-00001-of-00001.safetensors", 0, 8)

class TestPublicationCoverage(unittest.TestCase):
    def test_missing_extra_and_forged_replacements_rejected_before_publish(self):
        fixture = TestEndToEndSyntheticMigration()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            parent, stage, candidate = (base / n for n in ("parent", "stage", "candidate"))
            digest, _ = fixture._create_synthetic_parent(parent)
            ext = PinnedHFExtractor(budget_bytes=10 * 1024 * 1024,
                                    fetcher=_build_mock_fetcher(fixture._create_mock_hf_repos()))
            sm = extract_to_stage(parent, stage, ext, expected_parent_sha=digest)
            sm_path = stage / "stage_manifest.json"
            original = json.dumps(sm)
            for mutation in ("missing_tensor_record", "missing_overlay", "wrong_digest", "duplicate_slot", "fake_source", "preserved_tensor"):
                bad = json.loads(original)
                r = next(r for r in bad["slot_receipts"] if r["action"] == "REPLACE")
                k = next(k for k in r["tensor_records"] if k.endswith("_q"))
                if mutation == "missing_tensor_record":
                    del r["tensor_records"][k]
                elif mutation == "missing_overlay":
                    del bad["overlays"][r["overlay_file"]]
                elif mutation == "wrong_digest":
                    r["tensor_records"][k]["new_sha256"] = "0" * 64
                elif mutation == "duplicate_slot":
                    bad["slot_receipts"].append(r)
                elif mutation == "fake_source":
                    r["tensor_records"][k]["source_repo"] = "unapproved/model"
                else:
                    r["tensor_records"][k]["old_sha256"] = r["tensor_records"][k]["new_sha256"]
                sm_path.write_text(json.dumps(bad))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    assemble_and_publish(parent, stage, candidate, expected_parent_sha=digest, strict_v9b_counts=False)
                self.assertFalse(candidate.exists())
            sm_path.write_text(original)
            with self.assertRaises(ValueError):
                assemble_and_publish(parent, stage, candidate, expected_parent_sha=digest,
                                     strict_v9b_counts=False, allow_partial=True)
            self.assertEqual(sha256_file(parent / "provenance_manifest.json"), digest)
            unrelated = base / "unrelated"
            unrelated.mkdir()
            (unrelated / "keep").write_text("retain")
            with self.assertRaises(ValueError):
                rollback_candidate(unrelated, parent, expected_parent_sha=digest)
            self.assertTrue((unrelated / "keep").is_file())
            with self.assertRaises(ValueError):
                assemble_and_publish(parent, stage, parent / "nested", expected_parent_sha=digest, strict_v9b_counts=False)

    def test_standalone_does_not_publish_missing_tensor_or_bad_router(self):
        fixture = TestStandaloneNotebookRegression()
        nb = _load_standalone_notebook_module()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            parent, stage, candidate = (base / n for n in ("parent", "stage", "candidate"))
            digest, _ = fixture._build_27_slot_56_exp_synthetic_parent(parent)
            args = dict(parent_dir=parent, stage_dir=stage, publish_dir=candidate,
                        expected_parent_sha=digest, strict_counts=False)
            sm = nb.run_migration(mode="extract_only", **args,
                                  fetcher=_build_mock_fetcher(fixture._build_large_mock_hf_repos()))
            sm_path = stage / "stage_manifest.json"
            record = next(r for r in sm["slot_receipts"] if r["action"] == "REPLACE")
            record["tensor_records"].pop(next(iter(record["tensor_records"])))
            sm_path.write_text(json.dumps(sm))
            with self.assertRaises(ValueError):
                nb.run_migration(mode="publish_only", **args)
            self.assertFalse(candidate.exists())
            self.assertEqual(sha256_file(parent / "provenance_manifest.json"), digest)

    def test_native_inventory_preflight_is_read_only_and_rejects_metadata_only_expansions(self):
        import importlib.util
        path = Path(__file__).resolve().parent.parent / "notebooks/research/cpu_four_source_inventory_preflight.py"
        spec = importlib.util.spec_from_file_location("migration_preflight", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td) / "parent"
            digest, _ = TestStandaloneNotebookRegression()._build_27_slot_56_exp_synthetic_parent(parent)
            before = {p.name: sha256_file(p) for p in parent.iterdir()}
            report = mod.inspect_inventory(parent, digest)
            self.assertEqual(report["status"], "VINCENT_FOUR_SOURCE_INVENTORY_HOLD")
            self.assertEqual(report["slots"], 27)
            self.assertEqual(report["expansions"], 56)
            self.assertTrue(any(x.startswith("physical-coverage:") for x in report["issues"]))
            self.assertEqual(before, {p.name: sha256_file(p) for p in parent.iterdir()})
            with self.assertRaises(ValueError):
                mod.inspect_inventory(parent, "0" * 64)

    def test_inventory_diagnostic_reports_failures_in_bounded_standard_fields(self):
        import importlib.util
        path = Path(__file__).resolve().parent.parent / "notebooks/research/cpu_four_source_inventory_diagnostic.py"
        spec = importlib.util.spec_from_file_location("inventory_diagnostics", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as td:
            parent = Path(td) / "parent"
            digest, _ = TestStandaloneNotebookRegression()._build_27_slot_56_exp_synthetic_parent(parent)
            result = mod.inspect_inventory(parent, digest)
            self.assertEqual(result["verdict"], "HOLD")
            self.assertIn("physical-coverage", result["quality_gate"]["failed"])
            self.assertEqual(result["quality_gate"]["metrics"]["slots"], 27)
            self.assertFalse(result["promotion_allowed"])
            self.assertEqual(result["checkpoint_writes"], 0)


class TestNativeParameterAccounting(unittest.TestCase):
    def _counters(self):
        import importlib.util
        from vincent.four_source_migration.inventory import compute_semantic_counts
        yield compute_semantic_counts
        root = Path(__file__).resolve().parent.parent / "notebooks/research"
        for file in ("cpu_four_source_migration_complete.py", "cpu_four_source_inventory_preflight.py",
                     "cpu_four_source_inventory_diagnostic.py", "cpu_four_source_inventory_count_repair.py"):
            spec = importlib.util.spec_from_file_location(file[:-3], root / file)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            yield mod.compute_semantic_counts

    def test_exact_83_trainable_branch_scales_not_quantization_metadata(self):
        shapes = {"layers.0.peers.0.base.weight_q": ([4, 32], "I8"),
                  "layers.0.peers.0.base.weight_scale": ([4], "F32"),
                  "layers.0.peers.1.base.norm_weight_q": ([16], "I8"),
                  "layers.0.peers.1.base.norm_weight_scale": ([1], "F32"),
                  "embed.weight": ([8, 8], "F32")}
        for l in range(3):
            for i in range(9):
                shapes[f"layers.{l}.peers.{i}.base.branch_scale"] = ([], "F32")
        for i in range(56):
            shapes[f"layers.0.peers.0.blocks.{i}.branch_scale"] = ([], "F32")
        locked = {"total": 144 + 64 + 83, "trainable": 64 + 83, "frozen": 144}
        for counter in self._counters():
            with self.subTest(counter=counter.__module__):
                counts, scales, physical = counter(shapes)
                self.assertEqual(counts, locked)
                self.assertEqual(scales, 5)
                self.assertEqual(physical, 296)
                self.assertEqual(physical, sum(math.prod(sh) for sh, _ in shapes.values()))

    def test_invalid_quantization_pairs_and_invalid_branch_scale_fail_closed(self):
        good = {"layers.0.peers.0.base.weight_q": ([4, 32], "I8"),
                "layers.0.peers.0.base.weight_scale": ([4], "F32"),
                "layers.0.peers.0.base.branch_scale": ([], "F32")}
        for counter in self._counters():
            for bad in (
                {"x_scale": ([3], "F32")},
                {"x_q": ([4, 32], "I8")},
                {**good, "layers.0.peers.0.base.weight_q": ([4, 32], "F32")},
                {**good, "layers.0.peers.0.base.weight_scale": ([3], "F32")},
                {**good, "layers.0.peers.0.base.weight_scale": ([4], "BF16")},
                {**good, "layers.0.peers.0.base.branch_scale": ([1], "F32")},
            ):
                with self.subTest(counter=counter.__module__, bad=bad), self.assertRaises(ValueError):
                    counter(bad)



if __name__ == "__main__":
    unittest.main()
