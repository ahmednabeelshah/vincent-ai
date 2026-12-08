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
