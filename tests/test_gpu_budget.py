import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_budget_matches_real_qwen3_32b_config_and_repo_estimator(tmp_path):
    out = tmp_path / "b.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/gpu_budget.py"), "--tflops", "500", "--usd-per-gpu-hour", "4",
                    "--out", str(out)], check=True, capture_output=True, cwd=ROOT)
    d = json.loads(out.read_text())
    assert d["model"]["params_computed"] == d["model"]["params_hf_reported"] == 32762123264
    assert d["model"]["kv_cache_kib_per_token_bf16"] == 256
    for g in d["vram"]:
        if g["grad_ckpt"] and g["repo_estimator_total_gib"]:
            assert abs(g["total_gib"] - g["repo_estimator_total_gib"]) / g["repo_estimator_total_gib"] < 0.15
    ckpt_8k = [g for g in d["vram"] if g["rank"] == 64 and g["seq"] == 8192 and g["micro_batch"] == 1 and g["grad_ckpt"]][0]
    assert ckpt_8k["fits_96gb"]
    assert "operator inputs" in d["label"]


def test_a10g_report_calibrated_on_measured_run_and_configs_agree(tmp_path):
    import yaml
    out = tmp_path / "a.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/gpu_budget.py"), "--a10g", "--out", str(out)], check=True,
                   capture_output=True, cwd=ROOT)
    d = json.loads(out.read_text())
    meas = d["calibration"]["measured"]
    assert (meas["tokens_per_s"], meas["peak_reserved_gib"], meas["model"]) == (1992.0, 4.25, "Qwen3-0.6B")
    der = d["calibration"]["derived"]
    assert 0 <= der["additive_overhead_gib"] < meas["peak_reserved_gib"]          # formula explains most of the peak
    assert 5 < der["achieved_tflops"] < 10 and der["mfu_vs_assumed_peak"] < 0.2
    q8 = d["qwen3_8b"]
    assert abs(q8["params"] - 8.19e9) / 8.19e9 < 0.01                              # published 8.2B
    rec = q8["recommended"]
    assert rec["est_reserved_gib"] < d["vram_limit_gib"] and "ESTIMATE" in rec["status"]
    lo, hi = rec["est_tokens_per_s_range"]
    assert lo < hi < meas["tokens_per_s"]                                            # 8B slower than measured 0.6B
    assert not d["qwen3_32b"]["feasible"] and "NOT feasible" in d["qwen3_32b"]["statement"]
    # monotone: more rank / seq / micro-batch never needs less memory
    g = {(r["optimizer"], r["rank"], r["seq"], r["micro_batch"]): r["est_reserved_gib_unchunked"] for r in q8["grid"]}
    assert all(g[(o, r, s, m)] <= g[(o, r, s, m * 2)] for (o, r, s, m) in g if (o, r, s, m * 2) in g)
    assert all(g[("paged_adamw_8bit", r, s, m)] < g[("adamw", r, s, m)] for (_, r, s, m) in g)
    cfg = yaml.safe_load((ROOT / "configs/a10g_qwen3_8b_qlora.yaml").read_text())
    assert (cfg["lora_r"], cfg["max_len"], cfg["efficiency"]["micro_batch"], cfg["efficiency"]["optimizer"]) == \
        (rec["rank"], rec["seq"], rec["micro_batch"], rec["optimizer"])
    assert cfg["efficiency"]["packing"]["enabled"] and cfg["efficiency"]["precision"]["compute"] == "bf16"
    big = yaml.safe_load((ROOT / "configs/staged_qlora_rtxpro6000.yaml").read_text())
    assert big["student"] == "Qwen/Qwen3-32B" and big["efficiency"]["packing"]["max_len"] == big["max_len"]
    committed = json.loads((ROOT / "docs/results/gpu_budget_a10g.json").read_text())
    assert committed == d                                                            # committed artefact is current


def test_packing_benchmark_corpus_waste_and_measured_ratio(tmp_path):
    out = tmp_path / "p.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/packing_benchmark.py"), "--n", "24", "--repeats", "1", "--out", str(out)],
                   check=True, capture_output=True, cwd=ROOT)
    d = json.loads(out.read_text())
    assert d["corpus_padding"]["lengths"]["n"] == 10306
    for row in d["corpus_padding"]["grid"]:
        assert row["packed_ffd"] < 2.0 and row["pad_to_max_len"] > 90
    t = d["cpu_throughput"]
    assert t["packed_ffd"]["padding_waste_pct"] < t["padded_random"]["padding_waste_pct"]
    assert t["packed_speedup_vs_padded_random"] > 0
