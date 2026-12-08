"""Reproducible-run manifest and the dry `plan` for the A10G 32B rank-64 quality run (nothing executes on a GPU).

run_manifest(...) records: seeds, lock file check (requirements-gpu-train.lock; a placeholder template is reported as
NOT ok, fail closed), git commit + dirty flag, dataset sha256 per split, config hash, locked-spec sha256, pinned model
revision, deterministic data-order digest, environment fingerprint. build_plan(...) validates the run config against
the locked spec and lays out what WOULD run: LR schedule, early stopping, curriculum, small-data guard, checkpoint sizes
and destination, long-context ladder projections.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import a10g_offload_spec as S
from . import long_context as LC
from . import quality as Q
from .data import dataset_sha256, row_id

ROOT = S.ROOT
LOCKFILE = ROOT / "requirements-gpu-train.lock"


def config_hash(cfg: Dict[str, Any]) -> str:
    return S.sha256_json(cfg)


def git_info(repo: Path = ROOT) -> Dict[str, Any]:
    """Commit + dirty flag via plain read-only git (global/system config ignored). 'unknown' when unavailable."""
    from vincent.safe_git import git_env
    try:
        env = git_env()
    except Exception:  # noqa: BLE001
        env = None
    def run(*args):
        return subprocess.run(["git", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null", *args],
                              cwd=repo, capture_output=True, text=True, timeout=20, env=env)
    try:
        head = run("rev-parse", "HEAD")
        if head.returncode != 0:
            return {"commit": "unknown", "dirty": None}
        st = run("status", "--porcelain")
        return {"commit": head.stdout.strip(), "dirty": bool(st.stdout.strip()) if st.returncode == 0 else None}
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None}


def lock_status(path: Path = LOCKFILE) -> Dict[str, Any]:
    from vincent.training import lockfile
    if not Path(path).is_file():
        return {"ok": False, "reason": f"{path} missing"}
    text = Path(path).read_text()
    rep = lockfile.check(text)
    return {"ok": rep["ok"], "pins_sha256": rep["pins_sha256"], "unpinned": rep["unpinned"], "path": str(path),
            "file_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "note": "template placeholders fail closed; freeze on the GPU node after a passing smoke run"}


def data_order_sha256(order: Sequence[Dict[str, Any]]) -> str:
    return hashlib.sha256("\n".join(row_id(r) for r in order).encode()).hexdigest()


def run_manifest(cfg: Dict[str, Any], *, splits: Optional[Dict[str, Sequence[Dict[str, Any]]]] = None,
                 train_order: Optional[Sequence[Dict[str, Any]]] = None, include_environment: bool = True) -> Dict[str, Any]:
    lk = cfg["locked"]
    tr = cfg["training"]
    m: Dict[str, Any] = {
        "kind": "vincent-quant-run-manifest-v1", "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "seeds": {"training": tr.get("seed"), "data_order": tr.get("seed"), "split": tr.get("seed")},
        "config_hash": config_hash(cfg), "spec_version": cfg.get("spec_version"), "spec_sha256": S.LOCKED_SHA256,
        "model": {"base_model": lk["base_model"], "revision": lk["revision"]},
        "git": git_info(), "lockfile": lock_status(),
        "datasets": {k: {"rows": len(v), "sha256": dataset_sha256(v)} for k, v in (splits or {}).items()},
        "data_order_sha256": data_order_sha256(train_order) if train_order is not None else None,
        "determinism": "data order = seed-keyed SHA-256 order + curriculum (pure function of rows and seed); "
                       "RNG states stored in every checkpoint's trainer_state.json",
    }
    if include_environment:
        from vincent.training.lockfile import fingerprint
        m["environment"] = fingerprint()
    return m


def build_plan(cfg: Dict[str, Any], *, train_tokens: Optional[int] = None, n_train_rows: Optional[int] = None,
               destination: str = "/Volumes/<catalog>/<schema>/<volume>/vincent/quant_v6") -> Dict[str, Any]:
    out: Dict[str, Any] = {"executes": False, "note": "plan only: no model download, no GPU, no Databricks call"}
    try:
        out["spec_check"] = S.validate_run_config(cfg)
    except S.SpecViolation as e:
        out["spec_check"] = {"ok": False, "violations": e.violations}
        return out
    tr = cfg["training"]
    steps = int(tr["max_steps"])
    sched = Q.LRSchedule.from_fraction(tr["lr"], steps, tr["warmup_fraction"], tr["min_lr_fraction"])
    trainable = cfg["locked"]["lora"]["trainable_parameters"]
    out["training"] = {
        "peak_lr": tr["lr"], "lr_grid": tr.get("lr_grid", list(Q.LR_GRID)), "lr_grid_justification": Q.LR_GRID_JUSTIFICATION,
        "schedule": {"warmup_steps": sched.warmup_steps, "total_steps": steps, "min_lr_fraction": sched.min_lr_fraction,
                     "preview": sched.preview()},
        "early_stopping": {"split": "validation", "metric": "validation_loss", "eval_every": tr["eval_every"],
                           "patience": tr["patience"], "min_delta": tr["min_delta"], "restore_best": True,
                           "test_split": "not consulted for selection (SplitGuard + selection_log.json)"},
        "curriculum": tr.get("curriculum"), "assistant_only_loss": tr.get("assistant_only_loss", True),
        "regularisation": {"lora_dropout": tr["lora_dropout"], "weight_decay": tr["weight_decay"],
                           "grad_clip": tr["grad_clip"]},
        "micro_batch": cfg["locked"]["batching"]["micro_batch"], "accumulation": tr["accumulation"],
        "seq_len": tr["seq_len"],
    }
    if train_tokens is not None:
        sd = tr.get("small_data", {})
        try:
            out["small_data_guard"] = Q.small_data_guard(train_tokens, trainable, refuse_ratio=sd.get("refuse_ratio", 1e-4),
                                                         warn_ratio=sd.get("warn_ratio", 1e-3),
                                                         allow_feasibility_only=sd.get("allow_feasibility_only", False))
        except Q.SmallDataRefused as e:
            out["small_data_guard"] = {"verdict": "refused", "reason": str(e)}
    else:
        out["small_data_guard"] = {"verdict": "unknown", "refuse_below_tokens": int(1e-4 * trainable),
                                   "reason": "no dataset given (pass --data)"}
    if n_train_rows is not None:
        out["training"]["train_rows"] = n_train_rows
    out["checkpoints"] = {**S.checkpoint_sizes(trainable), "destination": destination, "keep": f"best + last {tr['keep_last']}",
                          "chunk_bytes": 2 * S.MiB, "format": "sharded safetensors + manifest (per-shard sha256)"}
    out["long_context"] = LC.plan() if tr.get("long_context_validation") else {
        "current_seq_len": tr["seq_len"], "projection_1024": LC.memory_projection(1024)}
    out["v5_diagnosis"] = Q.diagnose_v5(ROOT / "runs/gpu_smoke/quant_32b_a10_v5_all_20261209.json")
    out["manifest_preview"] = run_manifest(cfg, include_environment=False)
    return out


def load_run_config(path: Optional[str]) -> Dict[str, Any]:
    """A run-config YAML ({spec_version, locked, training}) or, by default, the locked spec + tunable defaults."""
    if not path:
        S.load_spec()                                  # refuses a drifted committed spec
        return S.default_run_config()
    import yaml
    data = yaml.safe_load(Path(path).read_text())
    if "training" not in data and "tunable" in data:   # the spec YAML itself: build a run config from its defaults
        S.load_spec(path)
        t = data["tunable"]
        return S.default_run_config(**{k: v for k, v in t.items() if k in S.TUNABLE_DEFAULTS and k != "lr"},
                                    lr=t["lr"][1] if isinstance(t["lr"], list) else t["lr"],
                                    lr_grid=t["lr"] if isinstance(t["lr"], list) else [t["lr"]])
    return data


def count_tokens_approx(rows: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Without a tokenizer: assistant characters / 4 as a rough token count (reported as approximate)."""
    chars = sum(len(m["content"]) for r in rows for m in r["messages"] if m["role"] == "assistant")
    return {"assistant_chars": chars, "approx_assistant_tokens": chars // 4}


def main(argv: Optional[List[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="python -m vincent.quant.training",
                                 description="A10G 32B rank-64 quality run: dry plan only (never executes training)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="validate the run config and print what would run")
    p.add_argument("--config", help="run-config YAML (default: locked spec + tunable defaults)")
    p.add_argument("--data", help="train chat JSONL ({messages}) for the small-data guard")
    p.add_argument("--destination", default="/Volumes/<catalog>/<schema>/<volume>/vincent/quant_v6")
    p.add_argument("--json", action="store_true", help="print JSON only")
    a = ap.parse_args(argv)
    cfg = load_run_config(a.config)
    tokens = rows = None
    if a.data:
        from .data import load_chat_jsonl
        data = load_chat_jsonl(a.data)
        rows = len(data)
        tokens = count_tokens_approx(data)["approx_assistant_tokens"]
    plan = build_plan(cfg, train_tokens=tokens, n_train_rows=rows, destination=a.destination)
    if a.json:
        print(json.dumps(plan, indent=2, default=str))
    else:
        ok = plan["spec_check"].get("ok")
        print(f"A10G Qwen3-32B rank-64 disk-offload plan (NOT executed). spec check: {'PASS' if ok else 'REFUSED'}")
        if not ok:
            for v in plan["spec_check"]["violations"]:
                print("  refused:", v)
        else:
            for w in plan["spec_check"]["warnings"]:
                print("  warning:", w)
            t = plan["training"]
            print(f"  lr {t['peak_lr']:g} (grid {t['lr_grid']}), warmup {t['schedule']['warmup_steps']}/{t['schedule']['total_steps']}"
                  f" steps, cosine to {t['schedule']['min_lr_fraction']:g}x; micro {t['micro_batch']} x accum {t['accumulation']}")
            es = t["early_stopping"]
            print(f"  early stopping on validation loss every {es['eval_every']} steps, patience {es['patience']}, "
                  f"min_delta {es['min_delta']}, restore best; test split never used for selection")
            print(f"  small-data guard: {plan['small_data_guard']['verdict']}")
            c = plan["checkpoints"]
            print(f"  checkpoints -> {c['destination']}: adapter {c['adapter_fp32_bytes'] / 1e9:.2f} GB, optional "
                  f"optimizer state {c['optimizer_state_bytes'] / 1e9:.2f} GB, keep {c['keep']}")
            lc = plan["long_context"]
            pj = lc.get("projection_1024") or lc["projections"][0]
            print(f"  seq 1024 memory ESTIMATE: {pj['gpu']['low']['reserved_gib']}-{pj['gpu']['high']['reserved_gib']} GiB "
                  f"reserved vs guard {pj['guard_limit_gib']} GiB ({pj['verdict']})")
            print("  V5 diagnosis:", plan["v5_diagnosis"]["verdict"])
            g = plan["manifest_preview"]["git"]
            print(f"  git {g['commit'][:12]} dirty={g['dirty']}; lockfile ok={plan['manifest_preview']['lockfile']['ok']}")
    return 0 if plan["spec_check"].get("ok") else 2
