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
            self.assertIn(t_res["status"], ("TORCH_UNAVAILABLE", "TORCH_SANITY_CHECK_COMPLETE"))

            # Verify rollback removes candidate and leaves parent intact
            rb = rollback_candidate(publish, parent, expected_parent_sha=parent_sha)
            self.assertEqual(rb["status"], "ROLLBACK_COMPLETE")
            self.assertTrue(rb["parent_intact"])
            self.assertFalse(publish.exists())


if __name__ == "__main__":
    unittest.main()
