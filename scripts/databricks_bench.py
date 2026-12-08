"""Databricks benchmark + training PREPARATION (dry-run only). This script never launches a job, never calls the
Databricks API, never downloads weights or data, and never uses a GPU. It writes plans to disk for a human to review.

  bench       served model (vLLM serve profile YAML) + benchmark names ->
              plan.json (licence gate, staging manifest, estimates), job.json (Jobs API 2.1 shape), bench_notebook.py
  train-prep  output dir of `scripts/databricks_code.py prepare` + SFT config ->
              sft_plan.json (re-verified data manifest, holdout-leak proof, licence gate, memory/time plan), sft_job.json
  staged-prep same verified data + staged recipe YAML (configs/staged_recipe_qwen3_32b.yaml: SFT/curriculum -> RFT ->
              band-filtered GRPO) -> staged_plan.json with explicit gates (licence verified, decontaminated data,
              regression gate evidence, human approval). Dry-run only.

Licence gate is FAIL-CLOSED: any model in licenses.yaml or benchmark in benchmarks.yaml whose `verified_on` is null
blocks the plan (`launchable: false`, exit code 2). All cost/time numbers are estimates from vincent.training.gpu
(spec-sheet assumptions, uncalibrated) and operator-supplied prices; none was measured.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from vincent import licensing  # noqa: E402
from vincent.datafactory import train_guard  # noqa: E402
from vincent.benchmarks.registry import get_adapter, list_benchmarks, load_registry_yaml  # noqa: E402
from vincent.improve.promotion import holdout_leak_proof  # noqa: E402
from vincent.training.gpu import ALL_SPECS, GPUS, infer_estimate  # noqa: E402

UC_ROOT = "/Volumes/main/vincent_eval"
# GPU name in a serve profile -> (vincent.training.gpu preset, Databricks node type). Node types are cloud specific:
# "g5.xlarge" is the AWS A10G instance; the RTX PRO 6000 has no standard Databricks node type -> operator must fill it.
GPU_MAP = {"a10g": ("a10g", "g5.xlarge"), "rtx pro 6000": ("rtx_pro_6000_blackwell", "<OPERATOR: node type with RTX PRO 6000>")}
DEFAULT_PROMPT_TOKENS = {"none": 600, "python_sandbox": 400, "docker": 6000}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def base_model_of(model: str) -> str:
    return re.sub(r"-(AWQ|FP8|GPTQ.*|Int4|Int8)$", "", model)


def spec_of(model: str) -> Optional[str]:
    k = base_model_of(model).split("/")[-1]
    return k if k in ALL_SPECS else None


def weight_dtype(profile: Dict[str, Any]) -> str:
    m, q = profile["model"], (profile.get("quantization") or "")
    if m.endswith("-FP8") or q.startswith("fp8"):
        return "fp8"
    if m.endswith("-AWQ") or "awq" in q or "gptq" in q:
        return "nf4"            # 4-bit weight bytes proxy
    return "bf16"


def gpu_of(profile: Dict[str, Any]):
    g = str(profile.get("gpu", "")).lower()
    for k, v in GPU_MAP.items():
        if k in g:
            return v
    raise SystemExit(f"unknown GPU {profile.get('gpu')!r}; known: {list(GPU_MAP)}")


def licence_gate(models: List[str], benchmarks: List[str], registry: Optional[Dict[str, dict]] = None,
                 bench_yaml: Optional[Dict[str, dict]] = None) -> Dict[str, Any]:
    """strict=True: verified_on must be set by a human for every model and every benchmark."""
    out: Dict[str, Any] = {"models": [], "benchmarks": [], "blocked": []}
    for m in models:
        d = licensing.check_student(m, registry=registry, strict=True)
        out["models"].append({"model": m, "allowed": d.allowed, "reason": d.reason})
        if not d.allowed:
            out["blocked"].append(f"model {m}: {d.reason}")
    by = bench_yaml if bench_yaml is not None else load_registry_yaml()
    for b in benchmarks:
        e = by.get(b, {})
        ok = bool(e.get("verified_on"))
        reason = f"license={e.get('license')} access={e.get('access')}" if ok else "benchmark terms not yet human-verified (verified_on is null)"
        out["benchmarks"].append({"benchmark": b, "allowed": ok, "reason": reason, "terms": e.get("terms")})
        if not ok:
            out["blocked"].append(f"benchmark {b}: {reason}")
    out["pass"] = not out["blocked"]
    return out


def staging_manifest(benchmarks: List[str], data_root: str) -> List[Dict[str, Any]]:
    by = load_registry_yaml()
    rows = []
    for b in benchmarks:
        e, meta = by[b], get_adapter(b).meta
        rows.append({"benchmark": b, "source": e.get("source"), "access": e.get("access"), "license": e.get("license"),
                     "terms": e.get("terms"), "canary": e.get("canary"),
                     "uc_paths": {k: f"{data_root}/{e[k]}" for k in ("data", "fewshot") if e.get(k)},
                     "split": meta.split, "official_items": meta.n_items, "execution": meta.execution,
                     "sha256": None, "staged_by": None,
                     "instructions": "operator downloads from `source` after accepting its terms, uploads to uc_paths, records sha256"})
    return rows


def estimates(profile: Dict[str, Any], benchmarks: List[str], max_new: int, n_samples: int, items_cap: Optional[int],
              usd_per_gpu_hour: Optional[float]) -> Dict[str, Any]:
    gpu_key, _ = gpu_of(profile)
    spec = spec_of(profile["model"])
    tp = int(profile.get("tensor_parallel", 1))
    ctx = int(profile.get("max_model_len", 8192))
    if spec is None:
        return {"error": f"no ModelSpec for {profile['model']}"}
    inf = infer_estimate(ALL_SPECS[spec], GPUS[gpu_key], weight_dtype(profile), ctx=min(ctx, 8192), n_gpus=tp)
    tps = inf.get("decode_tokens_per_s_at_max") or 0.0
    rows, total_s = [], 0.0
    for b in benchmarks:
        meta = get_adapter(b).meta
        n = int(meta.n_items) if str(meta.n_items).isdigit() else None
        n = min(n, items_cap) if (n and items_cap) else (n or items_cap)
        gen_tok = (n or 0) * n_samples * max_new
        prompt_tok = (n or 0) * n_samples * DEFAULT_PROMPT_TOKENS.get(meta.execution, 600)
        # decode-bound estimate + prefill at ~10x decode throughput (assumption); x1.5 overhead (scheduling, scoring)
        sec = (gen_tok / tps + prompt_tok / (10 * tps)) * 1.5 if tps and n else None
        total_s += sec or 0.0
        rows.append({"benchmark": b, "items": n, "items_note": None if n else f"official size '{meta.n_items}' not numeric: pass --items-cap",
                     "gen_tokens": gen_tok, "prompt_tokens": prompt_tok, "seconds": sec})
    hours = total_s / 3600 + 0.25          # + model load / vLLM warmup (assumption)
    return {"spec": spec, "gpu": gpu_key, "n_gpus": tp, "weight_dtype": weight_dtype(profile), "inference": inf, "per_benchmark": rows,
            "gpu_hours": round(hours * tp, 3), "usd": round(hours * tp * usd_per_gpu_hour, 2) if usd_per_gpu_hour else None,
            "confidence": "low: spec-sheet bandwidth, uncalibrated MFU, assumed prompt lengths; calibrate with one small real run",
            "price_note": "usd = gpu_hours * operator-supplied --usd-per-gpu-hour (DBU + VM); null if not supplied"}


NOTEBOOK = '''# Databricks notebook source
# MAGIC %md
# MAGIC # Vincent - served-model benchmark (generated by scripts/databricks_bench.py; review before running)
# MAGIC Starts vLLM from the serve profile, then runs vincent.benchmarks adapters through the OpenAI-compatible endpoint.
# MAGIC Refuses to run unless plan.json says `launchable: true` AND the widget DRY_RUN is "false".

# COMMAND ----------

import json, subprocess, sys, time
from pathlib import Path
dbutils.widgets.text("DRY_RUN", "true")
dbutils.widgets.text("PLAN", "{plan_path}")
plan = json.loads(Path(dbutils.widgets.get("PLAN")).read_text())
if not plan["launchable"] or dbutils.widgets.get("DRY_RUN") != "false":
    dbutils.notebook.exit(json.dumps({{"status": "dry_run_or_blocked", "blocked": plan["licence_gate"]["blocked"]}}))

# COMMAND ----------

sys.path.insert(0, plan["repo_root"])
from vincent.serve.infra.engines import VLLMBackend
from vincent.benchmarks.registry import get_adapter
from vincent.benchmarks.runner import run_benchmark
proc = subprocess.Popen(plan["serve"]["launch"].split())
backend = VLLMBackend(plan["serve"]["base_url"], plan["serve"]["served_model"])
for _ in range(180):
    if backend.healthy():
        break
    time.sleep(10)

class Served:
    name = plan["serve"]["served_model"]
    def generate(self, prompt):
        return backend.generate([{{"role": "user", "content": prompt}}], max_tokens=plan["max_new_tokens"], temperature=0.0)["text"]

results = {{}}
for row in plan["staging_manifest"]:
    a = get_adapter(row["benchmark"])
    items = a.load(row["uc_paths"]["data"], limit=plan["items_cap"])
    results[row["benchmark"]] = run_benchmark(a, Served(), items, Path(plan["output_dir"]) / f"{{row['benchmark']}}.jsonl",
                                               data_label=row["uc_paths"]["data"])
Path(plan["output_dir"], "summary.json").write_text(json.dumps(results, indent=2))
proc.terminate()
'''


def job_json(name: str, node_type: str, notebook_path: str, params: Dict[str, str], n_gpus: int) -> Dict[str, Any]:
    """Databricks Jobs API 2.1 create payload (NOT submitted). Placeholders must be filled by the operator."""
    return {"name": name, "max_concurrent_runs": 1, "timeout_seconds": 6 * 3600,
            "tags": {"project": "vincent", "generated_by": "scripts/databricks_bench.py", "dry_run_generated": "true"},
            "tasks": [{"task_key": name.replace("-", "_"), "notebook_task": {"notebook_path": notebook_path, "base_parameters": params},
                       "new_cluster": {"spark_version": "<OPERATOR: ML GPU runtime, e.g. 15.4.x-gpu-ml-scala2.12>", "node_type_id": node_type,
                                       "num_workers": 0, "spark_conf": {"spark.databricks.cluster.profile": "singleNode", "spark.master": "local[*]"},
                                       "custom_tags": {"ResourceClass": "SingleNode", "gpus": str(n_gpus)}}}]}


def cmd_bench(a) -> int:
    profile = yaml.safe_load(Path(a.serve_profile).read_text())
    bad = [b for b in a.benchmarks if b not in list_benchmarks()]
    if bad:
        raise SystemExit(f"unknown benchmarks {bad}")
    base = a.base_model or base_model_of(profile["model"])
    gate = licence_gate([base], a.benchmarks)
    _, node = gpu_of(profile)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    client = profile.get("client") or {"base_url": f"http://localhost:{profile.get('port', 8000)}/v1", "served_model": profile.get("served_model_name")}
    plan = {"kind": "benchmark", "dry_run": True, "launchable": gate["pass"], "repo_root": a.repo_root,
            "serve": {"profile": profile.get("name"), "model": profile["model"], "base_model": base, "launch": profile.get("launch"),
                      "base_url": client["base_url"], "served_model": client["served_model"]},
            "licence_gate": gate, "staging_manifest": staging_manifest(a.benchmarks, a.data_root),
            "estimates": estimates(profile, a.benchmarks, a.max_new_tokens, a.n_samples, a.items_cap, a.usd_per_gpu_hour),
            "max_new_tokens": a.max_new_tokens, "items_cap": a.items_cap, "output_dir": f"{UC_ROOT}/runs/bench/{profile.get('name')}"}
    plan_path = f"{UC_ROOT}/plans/{out.name}/plan.json"
    (out / "plan.json").write_text(json.dumps(plan, indent=2, default=str))
    (out / "bench_notebook.py").write_text(NOTEBOOK.format(plan_path=plan_path))
    tp = int(profile.get("tensor_parallel", 1))
    (out / "job.json").write_text(json.dumps(job_json(f"vincent-bench-{profile.get('name')}", node, f"{a.workspace_dir}/bench_notebook",
                                                      {"DRY_RUN": "true", "PLAN": plan_path}, tp), indent=2))
    print(json.dumps({"out": str(out), "launchable": plan["launchable"], "blocked": gate["blocked"][:5],
                      "gpu_hours": plan["estimates"].get("gpu_hours"), "usd": plan["estimates"].get("usd")}, indent=2))
    return 0 if gate["pass"] else 2


def _rows(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.exists() else []


def verify_prepared(prepared: Path, references: Optional[list] = None) -> Dict[str, Any]:
    """Re-verify a `databricks_code.py prepare` output instead of trusting report.json or the dataset card.

    Recomputes the hash split, train/holdout exact + near-duplicate leakage, n-gram overlap with the
    adversarial coding suite and public benchmark fixtures, file hashes against dataset_card.json and
    strict row-level licence provenance. Any contamination is a problem (refusal), never a warning.
    """
    report = json.loads((prepared / "report.json").read_text(encoding="utf-8"))
    results, train, holdout = _rows(prepared / "results.jsonl"), _rows(prepared / "train.jsonl"), _rows(prepared / "holdout.jsonl")
    passed = {(r["prompt_sha256"], r["response_sha256"]) for r in results if r.get("status") == "passed"}
    problems = []
    if report.get("ready_for_training") is not True:
        problems.append("report.ready_for_training is not true")
    sh = lambda s: hashlib.sha256(s.encode()).hexdigest()  # noqa: E731
    for split, rows in (("train", train), ("holdout", holdout)):
        for i, r in enumerate(rows):
            if (sh(r["prompt"]), sh(r["response"])) not in passed:
                problems.append(f"{split}[{i}] has no passing execution result")
    if report.get("rows") != {"train": len(train), "holdout": len(holdout)}:
        problems.append("row counts differ from report.json")
    leak = holdout_leak_proof([sh(r["prompt"]) for r in train], [sh(r["prompt"]) for r in holdout])
    if leak["overlap"]:
        problems.append(f"{leak['overlap']} prompts appear in both train and holdout")
    if not train or not holdout:
        problems.append("empty train or holdout split")
    for split, rows in (("train", train), ("holdout", holdout)):
        wrong = sum(train_guard.split_of(r["prompt"]) != split for r in rows)
        if wrong:
            problems.append(f"{wrong} {split} rows violate the hash split rule")
    references = train_guard.reference_texts() if references is None else references
    contamination = train_guard.contamination(train, holdout, references)
    for kind, n in contamination["counts"].items():
        if n:
            problems.append(f"contamination: {n} {kind.replace('_', ' ')} matches; refusing to train")
    corpus_eval = train_guard.corpus_eval_violations(train + holdout)
    if corpus_eval.get("count"):
        problems.append(f"contamination: {corpus_eval['count']} rows match the corpus eval split; refusing to train")
    contamination["corpus_eval"] = corpus_eval
    card_path = prepared / "dataset_card.json"
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else None
    if card is None:
        problems.append("dataset_card.json missing")
    else:
        for name in ("results", "train", "holdout"):
            path = prepared / f"{name}.jsonl"
            if path.exists() and card.get("files", {}).get(f"{name}.jsonl", {}).get("sha256") != sha256_file(path):
                problems.append(f"{name}.jsonl hash differs from dataset_card.json")
    provenance = train_guard.provenance(train + holdout, strict=True)
    n_res = len(results) or 1
    files = {n: sha256_file(prepared / f"{n}.jsonl") for n in ("results", "train", "holdout") if (prepared / f"{n}.jsonl").exists()}
    return {"ok": not problems, "problems": problems, "file_sha256": files, "verifier_pass_rate": len(passed) / n_res,
            "statuses": report.get("statuses"), "leak_proof": {k: v for k, v in leak.items() if not k.endswith("_hashes")},
            "rows": {"train": len(train), "holdout": len(holdout)}, "split_rule": train_guard.SPLIT_RULE,
            "contamination": contamination, "provenance": provenance,
            "dataset_card_sha256": sha256_file(card_path) if card is not None else None}


def cmd_train_prep(a) -> int:
    from vincent.training.jobs import run_sft
    prepared, out = Path(a.prepared), Path(a.out)
    ver = verify_prepared(prepared)
    cfg = yaml.safe_load(Path(a.config).read_text())
    uc = f"{a.data_root.rstrip('/')}/sft/{ver['file_sha256'].get('train', 'missing')[:12]}"
    cfg["data"], cfg["strict_license"] = f"{uc}/train.jsonl", True
    try:
        sft = run_sft(cfg, dry_run=True)
        plan_err = None
    except MemoryError as e:            # preflight says the plan cannot fit the GPU
        sft, plan_err = {"license": {"blocked": []}}, str(e)
    blocked = (list(sft["license"].get("blocked", [])) + ver["provenance"]["blocked"]
               + ([] if ver["ok"] else ver["problems"]) + ([plan_err] if plan_err else []))
    out.mkdir(parents=True, exist_ok=True)
    plan = {"kind": "sft", "dry_run": True, "launchable": not blocked, "blocked": blocked, "data_verification": ver,
            "staging": {"uc_dir": uc, "files": {f"{n}.jsonl": {"sha256": s, "uc_path": f"{uc}/{n}.jsonl"} for n, s in ver["file_sha256"].items()},
                        "rule": "holdout.jsonl is staged for evaluation only and must never be passed to training"},
            "job_config": cfg, "estimate": {k: v for k, v in sft.items() if k != "license"}, "license": sft["license"],
            "promotion": "a trained adapter is a candidate only: promotion needs signed PromotionEvidence (seed-level gate on the "
                         "holdout) and an operator approval token (vincent/improve/promotion.py)"}
    (out / "sft_plan.json").write_text(json.dumps(plan, indent=2, default=str))
    (out / "sft_job.json").write_text(json.dumps(job_json("vincent-sft", a.node_type, f"{a.workspace_dir}/notebooks/02_sft_qlora",
                                                          {"DRY_RUN": "true", "CONFIG": f"{uc}/sft_config.json"}, 1), indent=2))
    (out / "sft_config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps({"out": str(out), "launchable": plan["launchable"], "blocked": blocked[:5]}, indent=2))
    return 0 if plan["launchable"] else 2


def cmd_staged_prep(a) -> int:
    from vincent.training.jobs import run_grpo, run_sft
    prepared, out = Path(a.prepared), Path(a.out)
    recipe = yaml.safe_load(Path(a.config).read_text())
    ver = verify_prepared(prepared)
    uc = f"{a.data_root.rstrip('/')}/staged/{ver['file_sha256'].get('train', 'missing')[:12]}"
    stages, lic_blocked, plan_errors = [], [], []
    for st in recipe["stages"]:
        cfg = yaml.safe_load((ROOT / st["config"]).read_text())
        cfg["strict_license"] = True
        cfg["teachers"] = list(st.get("teachers", []))
        cfg["data"] = f"{uc}/train.jsonl"
        cfg["out_dir"] = f"{uc}/runs/{st['name']}"
        try:
            est = (run_grpo if st["kind"] == "grpo" else run_sft)(cfg, dry_run=True)
        except MemoryError as e:
            est = {"license": {"blocked": []}}
            plan_errors.append(f"{st['name']}: {e}")
        lic_blocked += [f"{st['name']}: {b}" for b in est["license"].get("blocked", [])]
        stages.append({**{k: v for k, v in st.items() if k != "config"}, "config_file": st["config"], "job_config": cfg,
                       "estimate": {k: v for k, v in est.items() if k != "license"}, "license": est["license"]})
    reg = json.loads(Path(a.regression_evidence).read_text()) if a.regression_evidence else None
    gates = {
        "licence_verified": {"pass": not lic_blocked and not ver["provenance"]["blocked"], "blocked": lic_blocked + ver["provenance"]["blocked"]},
        "decontaminated_data": {"pass": ver["ok"], "problems": ver["problems"]},
        "regression_gate": {"pass": bool(reg and reg.get("pass") is True),
                            "reason": "" if reg and reg.get("pass") is True else
                            "no passing regression-gate evidence (crossseed.seed_level_gate / PromotionEvidence) supplied"},
        "human_approval": {"pass": bool(a.approval_token), "reason": "" if a.approval_token else "no operator approval token"},
        "memory_preflight": {"pass": not plan_errors, "problems": plan_errors},
    }
    required = [g for g, on in recipe.get("gates", {}).items() if on] + ["memory_preflight"]
    blocked = [f"{g}: {json.dumps({k: v for k, v in gates[g].items() if k != 'pass'})}" for g in required if not gates[g]["pass"]]
    plan = {"kind": "staged", "dry_run": True, "launchable": not blocked, "blocked": blocked, "gates": gates, "stages": stages,
            "data_verification": ver, "student": recipe["student"],
            "evidence": "stage ordering supported only by tiny-model CPU runs (docs/results/training_strategies.json); not "
                        "evidence for large models. Each stage's output is a candidate gated by the regression gate before the next stage.",
            "rule": "holdout.jsonl is evaluation-only; never passed to any stage"}
    out.mkdir(parents=True, exist_ok=True)
    (out / "staged_plan.json").write_text(json.dumps(plan, indent=2, default=str))
    print(json.dumps({"out": str(out), "launchable": plan["launchable"], "blocked": [b[:160] for b in blocked]}, indent=2))
    return 0 if plan["launchable"] else 2


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bench")
    b.add_argument("--serve-profile", required=True)
    b.add_argument("--benchmarks", nargs="+", required=True)
    b.add_argument("--base-model", help="licence-registry name if it differs from the served checkpoint")
    b.add_argument("--out", required=True)
    b.add_argument("--max-new-tokens", type=int, default=1024)
    b.add_argument("--n-samples", type=int, default=1)
    b.add_argument("--items-cap", type=int)
    b.add_argument("--usd-per-gpu-hour", type=float)
    b.add_argument("--data-root", default=f"{UC_ROOT}/benchmarks")
    b.add_argument("--repo-root", default="/Workspace/Repos/vincent-ai")
    b.add_argument("--workspace-dir", default="/Workspace/Repos/vincent-ai/runs/bench")
    t = sub.add_parser("train-prep")
    t.add_argument("--prepared", required=True)
    t.add_argument("--config", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--data-root", default="/Volumes/main/vincent/data")
    t.add_argument("--node-type", default="<OPERATOR: GPU node type>")
    t.add_argument("--workspace-dir", default="/Workspace/Repos/vincent-ai")
    g = sub.add_parser("staged-prep")
    g.add_argument("--prepared", required=True)
    g.add_argument("--config", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--data-root", default="/Volumes/main/vincent/data")
    g.add_argument("--regression-evidence", help="JSON with pass: true from the seed-level regression gate")
    g.add_argument("--approval-token", help="operator approval token (human sign-off)")
    a = ap.parse_args(argv)
    return {"bench": cmd_bench, "train-prep": cmd_train_prep, "staged-prep": cmd_staged_prep}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
