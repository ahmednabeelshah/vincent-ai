"""CLI for the dual-GPU readiness layer. Nothing here starts GPU work unless `run` gets a valid authorization.

  python -m vincent.gpu_readiness profiles                      list profiles, invariants and memory ESTIMATES
  python -m vincent.gpu_readiness select --facts F.json [...]   which profile a run would use on those facts
  python -m vincent.gpu_readiness rehearse [--platform rtx|a10g] [--mode optimized]
                                                                CPU rehearsal with synthetic facts (no receipts)
  python -m vincent.gpu_readiness run --ckpt-dest D --repo-commit C [--mode ..] [--request ..]
                                     [--allow-a10g-fallback] [--confirm PHRASE]
                                                                the staged workflow on THIS host's GPU
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

from vincent.gpu_readiness import gates as G
from vincent.gpu_readiness import hardware as HW
from vincent.gpu_readiness import profiles as P
from vincent.gpu_readiness import receipts as RC

FAKE = {"rtx": ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", 95.59, (12, 0)),
        "a10g": ("NVIDIA A10G", 22.06, (8, 6))}


def _summary(state):
    return {"verdict": state["verdict"], "first_unpassed_gate": state.get("first_unpassed_gate"),
            "ready_profiles": state.get("ready_profiles"),
            "gates": {k: v["status"] for k, v in sorted(state["gates"].items(), key=lambda kv: int(kv[0]))}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m vincent.gpu_readiness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("profiles")
    s = sub.add_parser("select")
    s.add_argument("--facts", required=True)
    s.add_argument("--request", default="auto")
    s.add_argument("--mode", default="conservative")
    s.add_argument("--purpose", default="stress")
    s.add_argument("--receipts")
    s.add_argument("--allow-a10g-fallback", action="store_true")
    r = sub.add_parser("rehearse")
    r.add_argument("--platform", choices=sorted(FAKE), default="rtx")
    r.add_argument("--mode", default="optimized")
    r.add_argument("--request", default="auto")
    r.add_argument("--allow-a10g-fallback", action="store_true")
    g = sub.add_parser("run")
    g.add_argument("--ckpt-dest", required=True)
    g.add_argument("--repo-commit", required=True)
    g.add_argument("--request", default="auto")
    g.add_argument("--mode", default="conservative")
    g.add_argument("--allow-a10g-fallback", action="store_true")
    g.add_argument("--confirm", default="")
    g.add_argument("--stop-after", type=int, default=15)
    g.add_argument("--stress-steps", type=int, default=2)
    a = ap.parse_args(argv)

    if a.cmd == "profiles":
        out = {}
        for n in P.PROFILES:
            p = P.load_profile(n)
            gib = 22.06 if p["platform"] == "a10g" else 95.59
            out[n] = {"platform": p["platform"], "status": p["status"], "placement": p["placement"],
                      "limits": p["limits"], "identity": P.resolved_identity(p),
                      "estimate_assuming_total_gib": gib, "estimate": P.estimate_memory(p, total_gib=gib)}
        print(json.dumps(out, indent=1))
        return 0
    if a.cmd == "select":
        facts = HW.facts_from_dict(json.loads(Path(a.facts).read_text()))
        store = RC.ReceiptStore(Path(a.receipts)) if a.receipts else None
        print(json.dumps(P.select(facts, request=a.request, mode=a.mode, purpose=a.purpose, store=store,
                                  allow_a10g_fallback=a.allow_a10g_fallback), indent=1, default=str))
        return 0
    if a.cmd == "rehearse":
        with tempfile.TemporaryDirectory(prefix="vincent_rehearsal_") as d:
            ctx = G.Context(ckpt_dest=d, repo_commit="rehearsal", request=a.request, mode=a.mode,
                            allow_a10g_fallback=a.allow_a10g_fallback, rehearsal=True,
                            facts=HW.fake_facts(*FAKE[a.platform]), device="cpu",
                            probes={"weights": _offline_weights})
            st = G.run(ctx)
        print(json.dumps(_summary(st), indent=1))
        print("REHEARSAL: synthetic hardware facts, CPU only; no GPU gate ran and no receipt was written.")
        return 0 if st["verdict"] == "REHEARSAL_ONLY" else 1
    # run
    auth = G.make_authorization("any", a.repo_commit, phrase=a.confirm) if a.confirm else None
    ctx = G.Context(ckpt_dest=a.ckpt_dest, repo_commit=a.repo_commit, request=a.request, mode=a.mode,
                    allow_a10g_fallback=a.allow_a10g_fallback, authorization=auth, stress_steps=a.stress_steps)
    st = G.run(ctx, stop_after=a.stop_after)
    print(json.dumps(_summary(st), indent=1))
    return 0 if st["verdict"] == "READY" else 1


def _offline_weights(ctx):
    """Rehearsal stand-in for gate 6: the committed pinned config, counted on the meta device (no network)."""
    import torch
    from transformers import AutoModelForCausalLM, Qwen3Config
    raw = json.loads((P.ROOT / "configs" / "models" / "qwen3_32b_config.json").read_text())
    cfg = Qwen3Config(**{k: v for k, v in raw.items() if not k.startswith("_") and k not in ("architectures",
                                                                                              "transformers_version")})
    with torch.device("meta"):
        m = AutoModelForCausalLM.from_config(cfg)
    keys = ("num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads", "num_key_value_heads",
            "head_dim", "vocab_size")
    return {"logical_parameters": sum(p.numel() for p in m.parameters()),
            "config": {k: getattr(cfg, k) for k in keys}, "tokenizer_has_chat_template": True,
            "note": "rehearsal: committed config, tokenizer not loaded"}


if __name__ == "__main__":
    sys.exit(main())
