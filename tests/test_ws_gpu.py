import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import dataclasses

import pytest
import torch

torch.set_num_threads(1)
from vincent.training.estimator import ModelSpec, TrainPlan, estimate_memory
from vincent.training.gpu import GPUS, ALL_SPECS, Plan, flash_attention_support, infer_estimate, recommend, train_memory, train_time
from vincent.training.gpu.calib import activation_scaling, meta_param_count
from vincent.training.gpu.model import korthikanti_act_bytes, valid

B, A = GPUS["rtx_pro_6000_blackwell"], GPUS["a10g"]
S8 = ALL_SPECS["Qwen3-8B"]


def test_meta_param_counts_exact():
    for n in ("Qwen3-0.6B", "Qwen3-30B-A3B"):
        assert meta_param_count(ALL_SPECS[n]) == int(ALL_SPECS[n].params()["total"])


def test_activation_calibration_tiny_hf():
    t = ModelSpec("t", 2, 64, 4, 2, 16, 128, vocab=256, tie_embeddings=True)
    r = activation_scaling(t, seq=32, batch=1)
    assert 0.9 < r["sdpa"]["ratio"] < 1.15 and 0.9 < r["eager"]["ratio"] < 1.15
    assert abs(r["seq_doubling_ratio_sdpa"] - 2.0) < 0.05


def test_a10g_rejects_fp8_and_inference_na():
    assert "FP8" in valid(Plan("lora", "fp8"), A)
    assert "error" in infer_estimate(S8, A, "fp8")
    assert valid(Plan("lora", "fp8"), B) is None


def test_lora_no_double_count_matches_legacy_within_tolerance():
    old = estimate_memory(S8, TrainPlan("lora", "bf16", 4096, 1, True, 64, "all_linear", "adamw"), 96.0)["gb"]["total"]
    new = train_memory(S8, Plan("lora", "bf16", "full", "adamw", 4096, 1), B)["gib"]["total"]
    assert abs(old - new) < 3.5


def test_ckpt_ordering_and_flash():
    m = {c: train_memory(S8, Plan("lora", "bf16", c, "adamw", 4096, 1, flash=False), B)["gib"]["activations"] for c in ("none", "selective", "full")}
    assert m["full"] < m["selective"] < m["none"]
    f = train_memory(S8, Plan("lora", "bf16", "none", "adamw", 4096, 1, flash=True), B)["gib"]["activations"]
    assert abs(f - m["selective"]) < 1e-6          # flash == selective for attention core
    assert korthikanti_act_bytes(S8, 4096, False, "none") > korthikanti_act_bytes(S8, 4096, True, "none")


def test_optimizer_and_quant_bytes():
    g = lambda **k: train_memory(S8, Plan(**k), B)["gib"]
    assert g(method="full", dtype="bf16", optimizer="adamw8bit")["optimizer"] < g(method="full", dtype="bf16")["optimizer"]
    assert g(method="full", dtype="bf16", optimizer="paged_adamw8bit")["optimizer"] == 0
    assert g(method="qlora", dtype="nf4")["weights"] < g(method="lora", dtype="int8")["weights"] < g(method="lora", dtype="bf16")["weights"]


def test_zero3_shards_weights():
    p1 = train_memory(S8, Plan("full", "bf16", n_gpus=1), B)["gib"]
    p4 = train_memory(S8, Plan("full", "bf16", zero=3, n_gpus=4), B)["gib"]
    assert p4["weights"] < p1["weights"] / 3 and p4["optimizer"] < p1["optimizer"] / 3.9


def test_offload_throughput_pcie_bound_and_memory_drop():
    s = ALL_SPECS["Qwen3-32B"]
    base = Plan("qlora", "nf4", "full", "adamw", 2048, 1, 4)
    off = dataclasses.replace(base, offload_weights=True)
    assert train_memory(s, off, A, 64)["gib"]["weights"] < train_memory(s, base, A, 64)["gib"]["weights"] / 3
    slow = dataclasses.replace(A, pcie_gbs=0.5)
    assert train_time(s, off, slow)["bound"] == "transfer"
    assert train_time(s, off, A)["tokens_per_s"] <= train_time(s, base, A)["tokens_per_s"] + 1e-9


def test_packing_and_fp8_speed():
    p = Plan("lora", "bf16", "full", "adamw", 4096, 2, 4, mean_len=512)
    assert train_time(S8, p, B)["tokens_per_s"] > train_time(S8, dataclasses.replace(p, packing=False), B)["tokens_per_s"] * 4
    assert train_time(S8, dataclasses.replace(p, dtype="fp8"), B)["tokens_per_s"] > train_time(S8, p, B)["tokens_per_s"]


def test_inference_gqa_kv_and_concurrency():
    e = infer_estimate(S8, B, "bf16", "bf16", 8192)
    assert e["kv_bytes_per_token"] == 2 * 36 * 8 * 128 * 2
    assert infer_estimate(S8, B, "bf16", "fp8", 8192)["max_concurrent"] > 1.9 * e["max_concurrent"] - 2
    assert infer_estimate(ALL_SPECS["Qwen3-235B-A22B"], B, "bf16")["max_concurrent"] == 0


def test_recommender_fastest_fitting():
    r = recommend(ALL_SPECS["Qwen3-8B"], B, "lora")
    assert r["plan"]["mem_gib"]["total"] <= 0.95 * 96 and r["n_fitting"] > 1
    assert all(r["plan"]["tokens_per_s"] >= a["tokens_per_s"] for a in r["alternatives"])
    assert recommend(ALL_SPECS["Qwen3-235B-A22B"], A, "qlora", host_ram_gib=64.0)["plan"] is None
    assert recommend(ALL_SPECS["Qwen3-8B"], A, "lora")["plan"]["plan"]["dtype"] != "fp8"


def test_flash_support_honest():
    assert flash_attention_support("blackwell_sm120")["flash_attn_2"]["confidence"] == "low"
    assert flash_attention_support("ampere_sm86")["flash_attn_3"]["works"].startswith("no")
