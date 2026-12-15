"""Round 2 entrypoint for already reviewed V11 execution infrastructure."""

from pathlib import Path
import re

import torch

from vincent.neural_fusion.v10_resume import Budget
from vincent.neural_fusion.v11_benchmarks import audit_benchmark_contamination
from vincent.neural_fusion.v11_distillation import V11DistillationConfig
from vincent.neural_fusion.v11_execution import RunJournal, resource_receipt
from vincent.neural_fusion.v11_job_inputs import load_private_parent, read_pinned_json
from vincent.neural_fusion.v11_trainer import host_memory
from vincent.v11_research.eval_suite import score_seven_domain_task
from vincent.v11_research.ledger_audit import REGISTERED_DATASETS_29, REGISTERED_MODELS_27
from vincent.v11_research.torch_v11_adapter import load_reviewed_cached_artifact
from .benchmark import audit_splits, build_panel
from .learning import retention_gate, rng_for
from .neural import NativePolicy, Settings, WorkLimit, WorkMeter, preflight
from .study import Stage, _restore, evaluate_slice, fuse_training_cache, stage_identity, train_slice

_VOLUMES_ROOT = Path("/Volumes")


def _volume(path):
    path = Path(path)
    if (not path.is_absolute() or not path.is_relative_to(_VOLUMES_ROOT) or ".." in path.parts
            or len(path.relative_to(_VOLUMES_ROOT).parts) < 4
            or any(p.is_symlink() for p in (path, *path.parents))):
        raise ValueError("Round 2 requires private Volume paths")
    return path


def _read_sibling(directory, entry, cap):
    name = entry["file"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}\.json", name):
        raise ValueError("invalid reviewed input file")
    return read_pinned_json(_volume(directory / name), entry["sha256"], max_bytes=cap)


def _journal_bounds(doc, byte_cap):
    if (doc.keys() != {"max_bytes", "max_attempts"} or type(doc["max_bytes"]) is not int
            or not 4096 < doc["max_bytes"] <= byte_cap or type(doc["max_attempts"]) is not int
            or not 1 <= doc["max_attempts"] <= 4096):
        raise ValueError("invalid reviewed journal limits")
    return doc


def _capability_fixture(plan_path, entry, panel):
    """Load an approved evaluation-only panel. It never enters a learner."""
    doc = _read_sibling(plan_path.parent, entry, 2 * 1024**2)
    if (doc["schema"] != "vincent-round2-reviewed-capability-v1" or
            not re.fullmatch(r"[a-f0-9]{64}", entry["evaluation_rights_receipt_sha256"]) or
            not 64 <= len(doc["tasks"]) <= 512):
        raise ValueError("invalid independently reviewed capability panel")
    tasks = doc["tasks"]
    allowed = {"exact_math", "decimal_exact", "exact_token", "json_schema"}
    if any(task["verifier"]["type"] not in allowed or not 0 < len(task["prompt"]) <= 1500 for task in tasks):
        raise ValueError("unsupported capability evaluation task")
    if len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("duplicate capability task id")
    audit = audit_benchmark_contamination(tasks, [task.prompt for rows in panel.values() for task in rows])
    if not audit["contamination_clean"]:
        raise ValueError("capability panel overlaps generated experiment prompts")
    return tasks, audit


def _evaluate_capability(policy, tasks, root, identity, bounds, budget, reserve, seed):
    journal = RunJournal(root, identity, **bounds)
    meter = WorkMeter(10**12, budget, reserve)
    rows = []
    for index, task in enumerate(tasks):
        key = f"capability-{index:08d}"
        record = journal.get(key)
        if record:
            row = record[1]
            if row["id"] != task["id"]:
                raise ValueError("capability journal task mismatch")
        else:
            verdicts = {}
            candidate = policy.student
            try:
                for name, model in (("parent", policy.parent), ("candidate", candidate)):
                    policy.student = model
                    out = policy.generate(task["prompt"], meter, rng_for(policy.device, seed, index), greedy=True)
                    verdicts[name] = bool(out.complete and len(out.text) <= 512 and
                                          score_seven_domain_task(task, out.text)["passed"])
            except WorkLimit:
                return {"status": "CAPABILITY_EVALUATION_PAUSED", "scored": len(rows)}
            finally:
                policy.student = candidate
            row = {"id": task["id"], "domain": task["domain"], **verdicts}
            journal.put(key, row)
        rows.append(row)
    by_domain = {}
    for domain in sorted({r["domain"] for r in rows}):
        subset = [row for row in rows if row["domain"] == domain]
        by_domain[domain] = {"n": len(subset), "parent_correct": sum(r["parent"] for r in subset),
                             "candidate_correct": sum(r["candidate"] for r in subset)}
    return {"status": "CAPABILITY_EVALUATION_COMPLETE", "n": len(rows), "by_domain": by_domain,
            "wins": sum(r["candidate"] and not r["parent"] for r in rows),
            "losses": sum(r["parent"] and not r["candidate"] for r in rows)}


def run_reviewed_round2(plan_path, expected_sha256, stage, *, expected_device):
    plan_path = _volume(plan_path)
    plan = read_pinned_json(plan_path, expected_sha256, max_bytes=64 * 1024)
    if (plan["schema"] != "vincent-v11-round2-reviewed-job-v1" or stage not in ("preflight", "train", "evaluate", "capability")
            or plan["device"] != expected_device or expected_device not in ("cpu", "cuda")
            or not re.fullmatch(r"[a-f0-9]{40}", plan["source_commit"])
            or not re.fullmatch(r"[a-z0-9-]{1,40}", plan["experiment_id"])):
        raise ValueError("invalid reviewed Round 2 plan")
    budget = Budget(plan["invocation_seconds"])
    reserve = plan["reserve_seconds"]
    if not 0 < reserve < budget.seconds:
        raise ValueError("invalid invocation reserve")
    root = _volume(plan["journal_root"])
    parent_path = _volume(plan["parent"]["path"])
    if (root.name != "round2-" + plan["experiment_id"] or root.is_relative_to(parent_path)
            or parent_path.is_relative_to(root) or plan_path.is_relative_to(root)
            or root.is_relative_to(plan_path.parent)):
        raise ValueError("Round 2 inputs and checkpoint namespace overlap")
    if expected_device == "cuda":
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise ValueError("reviewed CUDA plan requires a single accelerator")
        if torch.cuda.get_device_name(0) != plan["gpu_name"]:
            raise ValueError("CUDA accelerator differs from reviewed plan")
    settings = Settings(**plan["settings"])
    schedule = [Stage(**config) for config in plan["stages"]]
    if (not 1 <= len(schedule) <= 8 or not 0 < plan["memory_cap_gib"] <= 256
            or not 5000 <= plan["work_cap"] <= 10**10 or not 1 <= plan["max_attempts_per_stage"] <= 1024
            or not 1 <= plan["checkpoint_every"] <= 128 or len(plan["teachers"]) > 27
            or type(plan["adaptive"]) is not bool):
        raise ValueError("invalid reviewed training limits")
    train_bounds = _journal_bounds(plan["training_journal"], 25 * 1024**3)
    eval_bounds = _journal_bounds(plan["evaluation_journal"], 128 * 1024**2)
    checkpoint_bytes = plan["checkpoint_max_bytes"]
    if not 4096 <= checkpoint_bytes <= 1024**3 or checkpoint_bytes >= train_bounds["max_bytes"]:
        raise ValueError("invalid reviewed snapshot size")
    panel = build_panel(plan["seed"], per_domain=plan["per_domain"])
    manifest = read_pinned_json(_volume(parent_path / "provenance_manifest.json"),
                                plan["parent"]["manifest_sha256"], max_bytes=2 * 1024**2)
    headroom = host_memory()["visible_headroom_bytes"]
    if not 0 < manifest["payload_bytes"] <= 1024**3:
        raise ValueError("parent payload exceeds inherited private V11 loader limit")
    if headroom is not None and 3 * manifest["payload_bytes"] + 64 * 1024**2 >= .9 * headroom:
        raise MemoryError("insufficient host memory to restore the private parent")
    model, tok, _ = load_private_parent(parent_path, plan["parent"]["manifest_sha256"])
    if set(model.peer_ids) != {record.repo for record in REGISTERED_MODELS_27}:
        raise ValueError("private checkpoint differs from the registered 27 peers")
    if len(REGISTERED_DATASETS_29) != 29 or any(row.admitted for row in REGISTERED_DATASETS_29):
        raise ValueError("dataset registry has changed")
    memory = preflight(model, settings, expected_device, plan["memory_cap_gib"])

    artifacts = []
    distilled = None
    fusion = None
    if any(item.method == "distill" for item in schedule):
        for entry in plan["teachers"]:
            name = entry["file"]
            if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}\.json", name):
                raise ValueError("invalid reviewed teacher cache filename")
            artifacts.append(load_reviewed_cached_artifact(
                _volume(plan_path.parent / name), entry["sha256"], entry["license_receipt_sha256"],
                V11DistillationConfig(max_seq_len=settings.max_context, max_artifact_bytes=8 * 1024**2,
                                      max_samples_per_teacher=512),
            ))
        distilled, fusion = fuse_training_cache(artifacts, panel["train"], tok, settings.max_context)
    elif plan["teachers"]:
        raise ValueError("teacher cache supplied without a distillation stage")

    info = {"plan_sha256": expected_sha256, "source_commit": plan["source_commit"], "memory": memory,
            "contamination": audit_splits(panel), "fusion": fusion, "models": 27, "datasets": 29,
            "datasets_admitted": 0, "provider_admission_verified": False, "promotion_allowed": False}
    identity = stage_identity([expected_sha256, plan["parent"]["manifest_sha256"], tok.sha256()],
                              plan["seed"], settings, schedule, panel, artifacts, expected_device,
                              {"gpu": plan.get("gpu_name"), "work_cap": plan["work_cap"]})
    if stage == "preflight":
        return {"status": "PREFLIGHT_COMPLETE", **info, "resources": resource_receipt(torch.device("cpu"), budget)}
    if stage != "train" and not (root / "training").is_dir():
        raise ValueError("evaluation requires an existing committed training journal")
    budget.check("model-allocation", reserve=reserve)
    policy = NativePolicy(model, tok, settings, expected_device, plan["memory_cap_gib"])
    del model
    journal = RunJournal(_volume(root / "training"), identity, **train_bounds)
    if stage == "train":
        report = train_slice(
            policy, panel, schedule, seed=plan["seed"], work_cap=plan["work_cap"],
            max_attempts_per_stage=plan["max_attempts_per_stage"], journal=journal,
            checkpoint_bytes=checkpoint_bytes, checkpoint_every=plan["checkpoint_every"],
            budget=budget, reserve=reserve, distilled=distilled,
        )
    else:
        progress, _, checkpoint_sha = _restore(policy, journal, checkpoint_bytes)
        if progress.stage != len(schedule) or not checkpoint_sha or progress.updates == 0:
            raise ValueError("evaluation requires a completed training checkpoint with updates")
        if stage == "capability":
            tasks, audit = _capability_fixture(plan_path, plan["capability_evaluation"], panel)
            report = _evaluate_capability(
                policy, tasks, _volume(root / "capability"),
                {**identity, "checkpoint": checkpoint_sha, "suite": plan["capability_evaluation"]["sha256"]},
                eval_bounds, budget, reserve, plan["seed"],
            )
            report.update(evidence="REVIEWED_EVALUATION_ON_PRIVATE_PARENT", capability_contamination=audit)
        else:
            options = dict(seed=plan["seed"], bounds=eval_bounds, budget=budget, reserve=reserve)
            report, rows = evaluate_slice(
                policy, panel, identity={**identity, "checkpoint": checkpoint_sha}, root=_volume(root / "candidate"),
                adaptive=plan["adaptive"], **options,
            )
            if report["status"] == "EVALUATION_COMPLETE":
                candidate = policy.student
                policy.student = policy.parent
                try:
                    baseline, reference = evaluate_slice(
                        policy, panel, identity={**identity, "reference": True}, root=_volume(root / "reference"), **options,
                    )
                finally:
                    policy.student = candidate
                report["parent_status"] = baseline["status"]
                if baseline["status"] == "EVALUATION_COMPLETE":
                    report["parent_test"] = baseline["test"]
                    report["retention_gate"] = retention_gate(reference["retention"], rows["retention"])
                else:
                    report["status"] = "EVALUATION_PAUSED"
            report["evidence"] = "SYNTHETIC_PANEL_ON_REVIEWED_PRIVATE_PARENT"
        report["checkpoint_sha256"] = checkpoint_sha
    return {**report, **info, "resources": resource_receipt(policy.device, budget)}
