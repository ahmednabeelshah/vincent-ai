"""Staged QLoRA pipeline CLI (Qwen3-32B, RTX PRO 6000 Blackwell). No GPU work, no downloads, no job submission.

  memory   estimator tables (single and multi-GPU) -> JSON
  plan     plan + data staging manifest + Databricks job JSON (DRY_RUN=true) + gate report -> --out dir (exit 2 if a gate fails)
  smoke    CPU run of the SAME code path (staged_qlora.run_staged) on a randomly initialised tiny Qwen3 + peft LoRA (fp32;
           NF4 is not exercised: bitsandbytes is GPU-only), including a simulated preemption and resume.
Run: OMP_NUM_THREADS=1 nice -n 10 /opt/vvenv/bin/python scripts/staged_qlora.py smoke --out <dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from vincent.training import staged_qlora as SQ  # noqa: E402


def cmd_memory(a) -> int:
    rows = SQ.memory_grid()
    fit = [r for r in rows if r["fits"]]
    out = {"label": "ESTIMATES from vincent.training.gpu (spec-sheet + tiny-CPU-calibrated formulas), NOT measured on a GPU",
           "gpu": "rtx_pro_6000_blackwell (96 GB)", "model": "Qwen3-32B", "n_rows": len(rows), "n_fit": len(fit),
           "grpo": {f"r{r}_new{n}_P{pg[0]}xG{pg[1]}": SQ.grpo_memory(lora_r=r, max_new=n, prompts_per_iter=pg[0], group=pg[1])
                    for r in (32, 64) for n in (1024, 4096) for pg in ((8, 8), (4, 8))},
           "rows": rows}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({"out": a.out, "fit": len(fit), "of": len(rows)}))
    return 0


def _sha(p: Path):
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def _rows(prepared, name):
    if not prepared or not (prepared / name).exists():
        return None
    return [json.loads(x) for x in (prepared / name).read_text().splitlines() if x.strip()]


def cmd_plan(a) -> int:
    cfg = yaml.safe_load(Path(a.config).read_text())
    cfg["config_path"] = a.config
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    prepared = Path(a.prepared) if a.prepared else None
    manifest = {"uc_root": cfg["data"]["root"], "files": [
        {"role": k, "uc_path": f"{cfg['data']['root']}/{cfg['data'][k]}",
         "local": str(prepared / cfg["data"][k]) if prepared else None,
         "sha256": _sha(prepared / cfg["data"][k]) if prepared else None,
         "use": "evaluation only" if k == "holdout" else "training"} for k in ("train", "rl_prompts", "holdout")],
        "operator": "copy with `databricks fs cp`, re-run plan against the staged copy, compare sha256"}
    reg = json.loads(Path(a.regression_evidence).read_text()) if a.regression_evidence else None
    gates = SQ.check_gates(cfg, train_rows=_rows(prepared, cfg["data"]["train"]), holdout_rows=_rows(prepared, cfg["data"]["holdout"]),
                           regression_evidence=reg, approval_token=a.approval_token)
    (out / "plan.json").write_text(json.dumps({**SQ.plan(cfg), "gates": gates, "launchable": gates["all_pass"]}, indent=1, default=str))
    (out / "data_manifest.json").write_text(json.dumps(manifest, indent=1))
    for n in (1, 4):
        (out / f"databricks_job_{n}gpu.json").write_text(json.dumps(SQ.databricks_job(cfg, n_gpus=n), indent=1))
    print(json.dumps({"out": str(out), "launchable": gates["all_pass"],
                      "failed_gates": [k for k, v in gates.items() if k != "all_pass" and not v["pass"]]}))
    return 0 if gates["all_pass"] else 2


def smoke(out: Path, steps: int = 6) -> dict:
    """Tiny random Qwen3 (no download) + peft LoRA through run_staged, with a simulated SFT preemption and resume."""
    import torch
    import transformers
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from vincent.training import algos, tasks
    from vincent.training.hf import HFCodec, HFTrainConfig, load_model
    torch.manual_seed(0)
    path = out / "tiny_qwen3"
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    tk.train_from_iterator([f"{a}+{b}={a + b}" for a in range(30) for b in range(30)],
                           trainers.BpeTrainer(vocab_size=200, special_tokens=["<pad>", "<eos>"],
                                               initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok = transformers.PreTrainedTokenizerFast(tokenizer_object=tk, pad_token="<pad>", eos_token="<eos>")
    tok.save_pretrained(path)
    qc = transformers.Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                                  num_key_value_heads=1, head_dim=16, max_position_embeddings=64, tie_word_embeddings=False)
    transformers.Qwen3ForCausalLM(qc).save_pretrained(path)          # randomly initialised: NOT a capability test
    hcfg = HFTrainConfig(base_model=str(path), spec="Qwen3-0.6B", method="lora", lora_r=4, lora_alpha=8, max_len=32, grad_ckpt=True,
                         precision="fp32", attn_impl="eager", lora_targets=["q_proj", "v_proj", "down_proj"])
    model, tok = load_model(hcfg, device_map=None)
    codec = HFCodec(tok, 32, chat=False)
    gold = tasks.make("+", 64, 0, hi=9)
    prompts = [p for p, _ in tasks.make("+", 16, 1, hi=9)]

    def verify(p, c):            # random model never solves anything; alternate accept so RFT/GRPO groups have variance
        return len(c) % 2 == 0
    cfg = {"student": "smoke-student", "seed": 0, "stages": {
        "sft": {"steps": steps, "lr": 1e-3, "bs": 8, "ckpt_every": 2},
        "rft": {"steps": 2, "lr": 1e-3, "bs": 8, "n": 2, "max_new": 3, "ckpt_every": 1},
        "grpo": {"iters": 2, "lr": 1e-4, "beta": 0.05, "P": 2, "G": 2, "max_new": 3, "band": (0.0, 1.0), "ckpt_every": 1}}}
    gates = SQ.check_gates({"student": "smoke-student"}, train_rows=[{"prompt": p, "response": c} for p, c in gold],
                           holdout_rows=[{"prompt": "holdout only 77+88=", "response": "165"}], references=[],
                           regression_evidence={"pass": True, "source": "smoke"}, approval_token="smoke",
                           registry={"smoke-student": {"training_use": "allowed", "license": "test", "verified_on": "2026-12-08"}})

    def ev(m):
        with torch.no_grad():
            return {"acc": 0.0, "loss": round(float(algos.sft_loss(m, *codec.collate(gold[:8]))[0]), 4)}
    ck = out / "ckpt"
    try:
        SQ.run_staged(cfg, model, codec, gold, prompts, verify, ev, ck, gates, dry_run=False, _stop_after={"sft": steps // 2})
        raise AssertionError("expected simulated preemption")
    except KeyboardInterrupt:
        pass
    model2, _ = load_model(hcfg, device_map=None)                    # "restarted job": fresh weights, same checkpoint dir
    rep = SQ.run_staged(cfg, model2, codec, gold, prompts, verify, ev, ck, gates, dry_run=False)
    for st in rep["stages"].values():
        st.pop("log", None)
    return {"label": "CPU SMOKE on a random tiny Qwen3 (plumbing only, no capability claim; LoRA fp32, NF4 not exercised)",
            "gates_all_pass": gates["all_pass"], "sft_resumed_from": rep["stages"]["sft"]["resumed_from"], "report": rep}


def cmd_smoke(a) -> int:
    out = Path(a.out or tempfile.mkdtemp())
    out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(smoke(out), indent=1, default=str)[:4000])
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("memory")
    m.add_argument("--out", default=str(ROOT / "docs/results/qlora_rtxpro6000_memory.json"))
    p = sub.add_parser("plan")
    p.add_argument("--config", default=str(ROOT / "configs/staged_qlora_rtxpro6000.yaml"))
    p.add_argument("--out", required=True)
    p.add_argument("--prepared", help="local dir with train.jsonl / rl_prompts.jsonl / holdout.jsonl")
    p.add_argument("--regression-evidence")
    p.add_argument("--approval-token")
    s = sub.add_parser("smoke")
    s.add_argument("--out")
    a = ap.parse_args(argv)
    return {"memory": cmd_memory, "plan": cmd_plan, "smoke": cmd_smoke}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
