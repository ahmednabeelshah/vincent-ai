"""Fetch only pinned public model metadata and selected Safetensors byte ranges.

No complete model shard is downloaded. Extracted tensors remain in RAM and are
discarded after candidate receipts are printed. Never reads private checkpoints.
"""
from __future__ import annotations
import ast
import hashlib
import json
import tempfile
import urllib.request

import torch
import tiktoken
from tiktoken.load import load_tiktoken_bpe
from tokenizers import Tokenizer

from vincent.model_ingestion.native_ingestion import (
    HTTPRangeSource, align_token_byte_spans, build_isolated_candidate, decode_deepseek_expert,
    extract_qwen4_expert, extracted_to_torch, read_safetensors_index,
    split_qwen4_expert, swiglu_expert_forward,
)
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.neural_fusion.vincent_native.architecture import HeterogeneousPeerBranch

PARENT_MANIFEST_SHA256 = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
DEEPSEEK = {
    "repo": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
    "revision": "8108c1f477ea07125394e8be834696f6f9b13cfe",
    "config_sha256": "8be45ce0476004a3f529fd896115a4a2e800a129ad2d3ec05b16050f52e21879",
    "index_sha256": "defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e",
    "total_size": 510286023000,
}
QWEN = {
    "repo": "Qwen/Qwen4-35B-A3B",
    "revision": "c93e56b88723044caa5fb44d752795e41f7a0cc8",
    "total_size": 113646523896,
}
MAX_METADATA_BYTES = 16 * 1024 * 1024


def get_metadata(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"Accept-Encoding": "identity"})
    with urllib.request.urlopen(req, timeout=60) as response:
        if response.status != 200 or response.headers.get("Content-Encoding", "identity") != "identity":
            raise RuntimeError("Pinned metadata request failed or was content-encoded")
        data = response.read(MAX_METADATA_BYTES + 1)
    if not data or len(data) > MAX_METADATA_BYTES:
        raise RuntimeError("Model metadata exceeds explicit bound")
    return data


def pinned_model(meta: dict) -> tuple[dict, dict, str, str]:
    base = f"https://huggingface.co/{meta['repo']}/resolve/{meta['revision']}"
    config_raw = get_metadata(base + "/config.json")
    index_raw = get_metadata(base + "/model.safetensors.index.json")
    config_sha = hashlib.sha256(config_raw).hexdigest()
    index_sha = hashlib.sha256(index_raw).hexdigest()
    if meta.get("config_sha256") and config_sha != meta["config_sha256"]:
        raise RuntimeError("DeepSeek config hash differs from pinned release")
    if meta.get("index_sha256") and index_sha != meta["index_sha256"]:
        raise RuntimeError("DeepSeek index hash differs from pinned release")
    config = json.loads(config_raw)
    index = json.loads(index_raw)
    if index.get("metadata", {}).get("total_size") != meta["total_size"]:
        raise RuntimeError("Pinned source model total size mismatch")
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise RuntimeError("Missing Safetensors weight_map")
    return config, weight_map, config_sha, index_sha




def verify_deepseek_tokenizer_byte_alignment() -> dict:
    base = f"https://huggingface.co/{DEEPSEEK['repo']}/resolve/{DEEPSEEK['revision']}"
    tokenizer_raw = get_metadata(base + "/tokenizer.json")
    encoding_raw = get_metadata(base + "/encoding/encoding.py")
    tok = Tokenizer.from_str(tokenizer_raw.decode("utf-8"))
    text = "DeepSeek tokenizer alignment sample: hello world 123."
    encoded = tok.encode(text, add_special_tokens=False)
    raw = text.encode("utf-8")
    char_to_byte = [0]
    for char in text:
        char_to_byte.append(char_to_byte[-1] + len(char.encode("utf-8")))
    pieces = [raw[char_to_byte[a]:char_to_byte[b]] for a, b in encoded.offsets if b > a]
    if b"".join(pieces) != raw:
        raise RuntimeError("DeepSeek tokenizer offsets do not reconstruct the source text")
    vincent = VincentNeutralTokenizer(merges=[])
    ids = vincent.encode(text)
    vincent_pieces = [vincent.id_to_bytes[token_id] for token_id in ids]
    aligned = align_token_byte_spans(pieces, vincent_pieces)
    return {
        "tokenizer_json_sha256": hashlib.sha256(tokenizer_raw).hexdigest(),
        "prompt_encoding_sha256": hashlib.sha256(encoding_raw).hexdigest(),
        "source_token_count": len(encoded.ids),
        "vincent_byte_fallback_token_count": len(ids),
        "sample_utf8_bytes": len(raw),
        "overlap_segments": len(aligned.overlap_bytes),
        "aligned_utf8_bytes": int(aligned.overlap_bytes.sum()),
        "actual_vincent_merge_artifact_loaded": False,
        "control_tokens": "kept outside byte-span alignment; requires explicit protocol mapping",
    }


def verify_qwen_tokenizer_byte_alignment() -> dict:
    base = f"https://huggingface.co/{QWEN['repo']}/resolve/{QWEN['revision']}"
    vocab_raw = get_metadata(base + "/tiktoken.model")
    config_raw = get_metadata(base + "/tokenizer_config.json")
    tokenizer_code = get_metadata(base + "/tokenization_qwen4.py")
    chat_code = get_metadata(base + "/encoding_qwen4.py")
    tokenizer_config = json.loads(config_raw)
    tree = ast.parse(tokenizer_code.decode("utf-8"))
    pat_str = None
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "pat_str" for t in node.targets):
            pat_str = ast.literal_eval(node.value)
            break
    if not isinstance(pat_str, str):
        raise RuntimeError("Could not recover the official Qwen4 tokenizer regex")
    with tempfile.NamedTemporaryFile(prefix="qwen4-tokenizer-", suffix=".model") as vocab_file:
        vocab_file.write(vocab_raw)
        vocab_file.flush()
        ranks = load_tiktoken_bpe(vocab_file.name)
    base_tokens = len(ranks)
    added = tokenizer_config.get("added_tokens_decoder", {})
    known = {int(k): v["content"] for k, v in added.items()}
    special_tokens = {
        known.get(token_id, f"<|reserved_token_{token_id}|>"): token_id
        for token_id in range(base_tokens, 248320)
    }
    enc = tiktoken.Encoding(name="qwen4-pinned", pat_str=pat_str,
        mergeable_ranks=ranks, special_tokens=special_tokens)
    text = "Vincent tokenizer bridge: hello, world! 你好 — byte-span alignment."
    qwen_ids = enc.encode(text, disallowed_special=())
    qwen_pieces = [enc.decode_single_token_bytes(token_id) for token_id in qwen_ids]
    # The actual checkpoint-owned Vincent merge list is private; validate the
    # bridge against its byte-level fallback without pretending to load that list.
    vincent = VincentNeutralTokenizer(merges=[])
    vincent_ids = vincent.encode(text)
    vincent_pieces = [vincent.id_to_bytes[token_id] for token_id in vincent_ids]
    aligned = align_token_byte_spans(qwen_pieces, vincent_pieces)
    raw = text.encode("utf-8")
    if b"".join(qwen_pieces) != raw or b"".join(vincent_pieces) != raw:
        raise RuntimeError("Tokenizer byte reconstruction failed")
    return {
        "qwen_vocab_sha256": hashlib.sha256(vocab_raw).hexdigest(),
        "qwen_tokenizer_config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "qwen_tokenizer_code_sha256": hashlib.sha256(tokenizer_code).hexdigest(),
        "qwen_chat_encoder_sha256": hashlib.sha256(chat_code).hexdigest(),
        "qwen_vocab_size": enc.n_vocab,
        "sample_utf8_bytes": len(raw),
        "qwen_token_count": len(qwen_ids),
        "vincent_byte_fallback_token_count": len(vincent_ids),
        "overlap_segments": len(aligned.overlap_bytes),
        "aligned_utf8_bytes": int(aligned.overlap_bytes.sum()),
        "actual_vincent_merge_artifact_loaded": False,
        "control_tokens": "kept outside byte-span alignment; requires explicit protocol mapping",
    }


def source_handles(repo: str, revision: str, weight_map: dict, names: list[str]):
    handles = {}
    for name in names:
        shard = weight_map.get(name)
        if not isinstance(shard, str) or not shard.endswith(".safetensors"):
            raise RuntimeError("Pinned tensor is absent from the official weight_map: " + name)
        if shard not in handles:
            url = f"https://huggingface.co/{repo}/resolve/{revision}/{shard}"
            source = HTTPRangeSource(url, timeout=90, max_range_bytes=128 * 1024 * 1024)
            index = read_safetensors_index(source)
            handles[shard] = (source, index)
    return handles


def handle_receipt(handles: dict) -> dict:
    return {
        shard: {
            "bytes_read": source.bytes_read,
            "remote_size": source.size,
            "tensor_header_entries": len(index.tensors),
        }
        for shard, (source, index) in sorted(handles.items())
    }



def exercise_real_weight_adapter(repo: str, revision: str, tensors: dict,
        hidden_size: int, intermediate_size: int, swiglu_limit: float) -> dict:
    """Load actual extracted weights into the production peer adapter.

    Bridge pairs are deterministic synthetic fixtures because private parent
    activations are not accessible. The source expert outputs are computed from
    the actual extracted weights. This is a mechanical integration smoke test,
    not a native intelligence or retention benchmark.
    """
    torch.manual_seed(20261225)
    d_model, rows, train_count = 16, 8, 6
    vincent_input = torch.randn(rows, d_model)
    source_map = torch.randn(hidden_size, d_model) / (d_model ** 0.5)
    source_input = vincent_input @ source_map.T
    gate = tensors["gate_proj.weight"].float()
    up = tensors["up_proj.weight"].float()
    down = tensors["down_proj.weight"].float()
    source_output = swiglu_expert_forward(source_input, gate, up, down, swiglu_limit=swiglu_limit)
    target_map = torch.randn(d_model, hidden_size) / (hidden_size ** 0.5)
    vincent_output = source_output @ target_map.T
    pairs = {
        "vincent_input": vincent_input, "source_input": source_input,
        "source_output": source_output, "vincent_output": vincent_output,
        "train_count": train_count,
        "train_ids": [f"train-{i}" for i in range(train_count)],
        "heldout_ids": [f"heldout-{i}" for i in range(rows-train_count)],
    }
    spec = {"repo": repo, "revision": revision, "kind": "swiglu_expert_paired",
        "in_dim": hidden_size, "mid_dim": intermediate_size, "out_dim": hidden_size,
        "swiglu_limit": swiglu_limit}
    branch = HeterogeneousPeerBranch(spec, d_model, use_int8=True)
    stats = branch.load_peer_tensors(tensors, paired_activations=pairs)
    x = torch.randn(2, d_model)
    with torch.no_grad():
        output = branch(x)
        saved = {name: getattr(branch, name + "_q").clone() for name in ("gate", "up", "down")}
        for name in saved:
            getattr(branch, name + "_q").zero_()
        zero_output = branch(x)
        for name, value in saved.items():
            getattr(branch, name + "_q").copy_(value)
    contribution = float(torch.linalg.vector_norm(output-zero_output))
    if not torch.isfinite(output).all() or contribution <= 1e-6:
        raise RuntimeError("Actual extracted weights did not make a finite measurable adapter contribution")
    return {
        "adapter_kind": "swiglu_expert_paired",
        "adapter_d_model_fixture": d_model,
        "actual_source_expert_forward": True,
        "paired_activation_source": "synthetic deterministic fixture; not parent checkpoint activations",
        "input_calibration": stats["paired_alignment"],
        "quantization": stats["quantization"],
        "output_shape": list(output.shape),
        "output_sha256": hashlib.sha256(output.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest(),
        "contribution_l2_vs_zeroed_expert": contribution,
        "finite": bool(torch.isfinite(output).all()),
        "promotable": False,
    }


def main():
    torch.set_num_threads(2)

    # DeepSeek V4.1 Flash 1214: one real routed expert, all three FP4 matrices.
    dc, dwm, dconfig_sha, dindex_sha = pinned_model(DEEPSEEK)
    dt = dc["text_config"]
    qcfg = dc["quantization_config"]
    if (dc["model_type"] != "deepseek_v41"
            or dt["hidden_size"] != 5120
            or dt["moe_intermediate_size"] != 2304
            or dt["num_hidden_layers"] != 40
            or dt["n_routed_experts"] != 384
            or dt["num_experts_per_tok"] != 6
            or qcfg["expert_dtype"] != "fp4"
            or qcfg["scale_fmt"] != "ue8m0"):
        raise RuntimeError("DeepSeek V4.1 architecture/quantization contract drift")
    dexpert_names = []
    for proj in ("w1", "w2", "w3"):
        w = f"layers.0.ffn.experts.0.{proj}.weight"
        dexpert_names.extend((w, w.removesuffix(".weight") + ".scale"))
    dh = source_handles(DEEPSEEK["repo"], DEEPSEEK["revision"], dwm, dexpert_names)
    deepseek_tensors, deepseek_decode_receipts = decode_deepseek_expert(
        dwm, dh, layer=0, expert_id=0,
        hidden_size=dt["hidden_size"], intermediate_size=dt["moe_intermediate_size"],
    )
    deepseek_candidate_tensors = {
        name: tensor.to(torch.bfloat16).contiguous()
        for name, tensor in deepseek_tensors.items()
    }
    deepseek_candidate = build_isolated_candidate(
        candidate_id="deepseek-v4.1-flash-1214-layer0-expert0",
        source_model=DEEPSEEK["repo"], source_revision=DEEPSEEK["revision"],
        parent_manifest_sha256=PARENT_MANIFEST_SHA256, tensors=deepseek_candidate_tensors,
    )
    deepseek_adapter_smoke = exercise_real_weight_adapter(
        DEEPSEEK["repo"], DEEPSEEK["revision"], deepseek_candidate_tensors,
        dt["hidden_size"], dt["moe_intermediate_size"], dt["swiglu_limit"])
    del deepseek_tensors, deepseek_candidate_tensors

    # Qwen4: one real fused expert, gate/up split from the publisher tensor.
    qc, qwm, qconfig_sha, qindex_sha = pinned_model(QWEN)
    qt = qc["text_config"]
    if (qc["model_type"] != "qwen4_moe"
            or qc["architectures"] != ["Qwen4MoeForConditionalGeneration"]
            or qt["hidden_size"] != 2048
            or qt["moe_intermediate_size"] != 512
            or qt["num_hidden_layers"] != 40
            or qt["num_experts"] != 256
            or qt["num_experts_per_tok"] != 8):
        raise RuntimeError("Qwen4 architecture contract drift")
    qgate = "model.language_model.layers.0.mlp.experts.gate_up_proj"
    qdown = "model.language_model.layers.0.mlp.experts.down_proj"
    qh = source_handles(QWEN["repo"], QWEN["revision"], qwm, [qgate, qdown])
    qgate_raw, qdown_raw = extract_qwen4_expert(
        qwm, qh, layer=0, expert_id=0, num_experts=qt["num_experts"],
        hidden_size=qt["hidden_size"], intermediate_size=qt["moe_intermediate_size"],
    )
    qgate_tensor = extracted_to_torch(qgate_raw)
    qdown_tensor = extracted_to_torch(qdown_raw)
    qwen_tensors = split_qwen4_expert(
        qgate_tensor, qdown_tensor,
        hidden_size=qt["hidden_size"], intermediate_size=qt["moe_intermediate_size"],
    )
    deepseek_tokenizer_receipt = verify_deepseek_tokenizer_byte_alignment()
    qwen_tokenizer_receipt = verify_qwen_tokenizer_byte_alignment()
    qwen_candidate = build_isolated_candidate(
        candidate_id="qwen4-35b-a3b-layer0-expert0",
        source_model=QWEN["repo"], source_revision=QWEN["revision"],
        parent_manifest_sha256=PARENT_MANIFEST_SHA256, tensors=qwen_tensors,
    )
    qwen_adapter_smoke = exercise_real_weight_adapter(
        QWEN["repo"], QWEN["revision"], qwen_tensors,
        qt["hidden_size"], qt["moe_intermediate_size"], 0.0)

    receipt = {
        "status": "PUBLIC_SOURCE_TENSORS_EXTRACTED_AND_STAGED_IN_MEMORY",
        "private_parent_manifest_content_recovered": False,
        "parent_manifest_sha256_pinned": PARENT_MANIFEST_SHA256,
        "checkpoint_written": False,
        "promotion_enabled": False,
        "deepseek": {
            "repo": DEEPSEEK["repo"], "revision": DEEPSEEK["revision"],
            "config_sha256": dconfig_sha, "index_sha256": dindex_sha,
            "config_total_size": DEEPSEEK["total_size"],
            "layer": 0, "expert": 0, "swiglu_limit": dt["swiglu_limit"],
            "tokenizer_byte_alignment": deepseek_tokenizer_receipt,
            "raw_packed_and_scale_receipts": deepseek_decode_receipts,
            "adapter_smoke": deepseek_adapter_smoke,
            "candidate": {
                "tensor_count": len(deepseek_candidate.tensors),
                "logical_coefficients": deepseek_candidate.semantic_coefficients,
                "tensor_sha256": deepseek_candidate.tensor_hashes,
                "parent_manifest_sha256": deepseek_candidate.parent_manifest_sha256,
                "promotable": deepseek_candidate.promotable,
            },
            "shards": handle_receipt(dh),
            "weight_bytes_range_read": sum(x["bytes_read"] for x in handle_receipt(dh).values()),
        },
        "qwen4": {
            "repo": QWEN["repo"], "revision": QWEN["revision"],
            "config_sha256": qconfig_sha, "index_sha256": qindex_sha,
            "tokenizer_byte_alignment": qwen_tokenizer_receipt,
            "config_total_size": QWEN["total_size"],
            "layer": 0, "expert": 0,
            "raw_tensor_sha256": {
                qgate: qgate_raw.sha256, qdown: qdown_raw.sha256,
            },
            "adapter_smoke": qwen_adapter_smoke,
            "candidate": {
                "tensor_count": len(qwen_candidate.tensors),
                "logical_coefficients": qwen_candidate.semantic_coefficients,
                "tensor_sha256": qwen_candidate.tensor_hashes,
                "parent_manifest_sha256": qwen_candidate.parent_manifest_sha256,
                "promotable": qwen_candidate.promotable,
            },
            "shards": handle_receipt(qh),
            "weight_bytes_range_read": sum(x["bytes_read"] for x in handle_receipt(qh).values()),
        },
        "total_candidate_logical_coefficients": (
            deepseek_candidate.semantic_coefficients + qwen_candidate.semantic_coefficients
        ),
        "note": "Only one expert from each source is staged. This is not a complete source-model port or a promoted Vincent bank.",
    }
    print(json.dumps(receipt, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
