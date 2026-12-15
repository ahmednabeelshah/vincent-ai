"""Entrypoint for a server-reviewed, single-writer Databricks Jobs task."""

from dataclasses import replace
from pathlib import Path
import math
import re

import torch

from .v10_resume import Budget, file_sha
from .v11_benchmarks import audit_benchmark_contamination, score_v11_benchmark_task
from .v11_coding_agent import SecurePythonSandbox
from .v11_distillation import V11DistillationConfig, _safe_masked_ce, fuse_multi_teacher_targets
from .v11_execution import RunJournal, resource_receipt, run_evaluation_slice, run_training_slice, training_identity
from .v11_job_inputs import load_private_parent, load_teacher_artifact, read_pinned_json
from .v11_trainer import V11TrainerConfig, V11UnifiedTrainer, detect_hardware_profile, host_memory, read_resume_state

_VOLUMES_ROOT = Path("/Volumes")
_LEGACY = "vincent-v11-reviewed-job-v1"
_CURRENT = "vincent-v11-reviewed-job-v2"


def _supervised(plan, directory, tokenizer, config):
    from .v11_corpus import prepare_supervised_corpus

    entry = plan["corpus"]
    corpus = read_pinned_json(_input_path(directory, entry["file"]), entry["sha256"], max_bytes=16 * 1024**2)
    rights = read_pinned_json(_input_path(directory, entry["rights_file"]), entry["rights_sha256"], max_bytes=64 * 1024)
    return prepare_supervised_corpus(
        corpus, rights, tokenizer, corpus_sha256=entry["sha256"], rights_sha256=entry["rights_sha256"],
        max_seq_len=config.max_seq_len, seed=config.seed,
    )



def _input_path(directory, name):
    if not re.fullmatch(r"[A-Za-z0-9_-]+\.json", name):
        raise ValueError("Invalid reviewed input filename")
    return directory / name


def run_job(plan_path, expected_sha256, stage):
    plan_path = Path(plan_path)
    plan = read_pinned_json(plan_path, expected_sha256, max_bytes=64 * 1024)
    current = plan["schema"] == _CURRENT
    if plan["schema"] not in (_LEGACY, _CURRENT) or stage not in ("preflight", "train", "evaluate", "export"):
        raise ValueError("Invalid reviewed V11 plan or stage")
    if stage == "export" and not current:
        raise ValueError("Serving export requires a v2 lifecycle plan")
    method = plan.get("method", "sft") if current else "legacy-teacher-experiment"
    if current and method != "sft":
        raise ValueError("The v2 candidate path admits SFT; use a separately reviewed matched-control protocol for experimental transfer")
    budget = Budget(plan["invocation_seconds"])
    allow_cuda = plan["device"] == "cuda"
    if plan["device"] not in ("cpu", "cuda"):
        raise ValueError("The reviewed device must be explicit")

    hw = detect_hardware_profile()
    if allow_cuda and (hw.cuda_device_count != 1 or hw.gpu_name != plan["gpu_name"]):
        raise ValueError("CUDA device does not match the reviewed plan")
    if allow_cuda:
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(plan["distillation"]["seed"])

    root = Path(plan["journal_root"])
    # Require a new V11 namespace and keep all mounted inputs disjoint.
    parent_path = Path(plan["parent"]["path"])
    for path in (root, parent_path, plan_path):
        if (not path.is_absolute() or not path.is_relative_to(_VOLUMES_ROOT)
                or ".." in path.parts or any(p.is_symlink() for p in (path, *path.parents))):
            raise ValueError("V11 provider inputs must be private volume paths")
    if (root.name != "v11-" + plan["experiment_id"]
            or not re.fullmatch(r"[a-z0-9-]{1,48}", plan["experiment_id"])
            or root == plan_path.parent or root.is_relative_to(parent_path)
            or parent_path.is_relative_to(root) or plan_path.is_relative_to(root)):
        raise ValueError("Invalid or overlapping V11 experiment namespace")
    if len(plan["teachers"]) > 27:
        raise ValueError("Teacher inventory exceeds the 27 registered sources")
    dcfg = V11DistillationConfig(**plan["distillation"])
    if current:
        if plan["teachers"]:
            raise ValueError("SFT requires a verified corpus and zero teacher inputs")
        dcfg = replace(dcfg, kd_weight=0.0, feature_weight=0.0, relational_weight=0.0, aux_loss_coef=0.0)
        if not dcfg.replay_ce_weight > 0 or not dcfg.replay_kl_weight > 0:
            raise ValueError("SFT requires supervised replay and parent retention")
    if (not 1 <= dcfg.steps <= 1024 or not 1 <= dcfg.batch_size <= 8
            or not 1 <= dcfg.grad_accum_steps <= 16 or not 2 <= dcfg.max_seq_len <= 4096
            or not 1 <= dcfg.max_artifact_bytes <= 64 * 1024**2
            or not 1 <= dcfg.max_samples_per_teacher <= 4096):
        raise ValueError("Invalid bounded V11 training configuration")

    model, tokenizer, _ = load_private_parent(parent_path, plan["parent"]["manifest_sha256"])
    if len(model.peer_ids) != 27 or dcfg.max_seq_len > model.max_seq_len:
        raise ValueError("Checkpoint peer or context coverage drift")
    teachers = []
    for entry in plan["teachers"]:
        source = _input_path(plan_path.parent, entry["file"])
        if entry.get("format", "core") == "research-cache":
            from vincent.v11_research.torch_v11_adapter import load_reviewed_cached_artifact

            teacher = load_reviewed_cached_artifact(
                source, entry["sha256"], entry["license_receipt_sha256"], dcfg
            )
        elif entry.get("format", "core") == "core":
            teacher = load_teacher_artifact(source, entry["sha256"], dcfg)
        else:
            raise ValueError("Unknown reviewed teacher format")
        teachers.append(teacher)
    if len({a.spec.teacher_id for a in teachers}) != len(teachers):
        raise ValueError("Duplicate teacher identity")
    teacher_dims = {a.spec.teacher_id: a.spec.hidden_dim for a in teachers if a.spec.hidden_dim}
    if current:
        splits, fusion_audit = _supervised(plan, plan_path.parent, tokenizer, dcfg)
        validation = splits.pop("validation")
    else:
        examples, fusion_audit = fuse_multi_teacher_targets(tokenizer, teachers, config=dcfg)
        splits = {split: [row for row in examples if row.split == split] for split in ("train", "replay", "heldout")}
        validation = []
    del teachers

    config = V11TrainerConfig(distillation=dcfg, device_policy=plan["device"],
                              max_memory_gb=plan["memory_cap_gib"], use_reasoning_aux_heads=not current)
    identity = training_identity(expected_sha256, config, tokenizer, hw, **splits)
    if stage == "preflight":
        trainer = V11UnifiedTrainer(model, tokenizer, replace(config, dry_run=True), teacher_dims=teacher_dims)
        _, receipt = trainer.fit(splits["train"], replay_examples=splits["replay"],
                                 heldout_examples=splits["heldout"])
        return {**receipt, "plan_sha256": expected_sha256, "fusion": fusion_audit,
                "resources": resource_receipt(trainer.device, budget),
                "method": method, "provider_admission_verified": False, "promotion_allowed": False}

    train_root = root / "training"
    if stage in ("evaluate", "export") and not train_root.is_dir():
        raise ValueError("Evaluation requires existing training records")
    journal = RunJournal(train_root, identity, **plan["training_journal"])
    if stage == "train":
        trainer = V11UnifiedTrainer(model, tokenizer, config, teacher_dims=teacher_dims)
        del model
        report = run_training_slice(
            trainer, journal=journal, budget=budget, **splits,
            checkpoint_every=plan["checkpoint_every"], checkpoint_max_bytes=plan["checkpoint_max_bytes"],
            reserve_seconds=plan["reserve_seconds"],
        )
        return {**report, "method": method, "plan_sha256": expected_sha256, "promotion_allowed": False}

    committed = journal.get(f"step-{dcfg.steps:08d}")
    if committed is None:
        raise ValueError("Evaluation requires a committed final training snapshot")
    directory, snapshot = committed
    if snapshot["bytes"] > plan["checkpoint_max_bytes"]:
        raise ValueError("Evaluation snapshot exceeds the reviewed byte cap")
    headroom = host_memory()["visible_headroom_bytes"]
    if headroom is not None and snapshot["bytes"] > int(0.9 * headroom):
        raise MemoryError("Insufficient host headroom to read the candidate snapshot")
    state = read_resume_state(directory / "resume.pt", max_step=dcfg.steps)
    if state["global_step"] != dcfg.steps or (current and state["skipped_nonfinite_steps"] != 0):
        raise ValueError("Final checkpoint step mismatch")
    model.load_state_dict(state["student_state"], strict=True)
    del state
    device = torch.device(plan["device"])
    candidate = model.eval()

    evaluation = plan["evaluation"]
    tasks = read_pinned_json(_input_path(plan_path.parent, evaluation["file"]), evaluation["sha256"],
                             max_bytes=2 * 1024**2)
    if not 1 <= len(tasks) <= 512 or not 1 <= evaluation["max_new_tokens"] <= 128:
        raise ValueError("Invalid reviewed evaluation bounds")
    audit = audit_benchmark_contamination(tasks, [r.prompt for r in splits["train"] + splits["replay"] + validation])
    if not audit["contamination_clean"]:
        raise ValueError("Reviewed evaluation suite overlaps training prompts")
    benchmark_format = evaluation.get("format", "core")
    unscored = []
    if benchmark_format == "research-seven-domain":
        from vincent.v11_research.eval_suite import score_seven_domain_task

        unscored = [task["id"] for task in tasks if task["verifier"]["type"] == "python_sandbox"]
        tasks = [task for task in tasks if task["verifier"]["type"] != "python_sandbox"]
    elif benchmark_format == "core":
        unscored = [task["id"] for task in tasks if task["spec"]["verifier"] == "python_sandbox"]
        tasks = [task for task in tasks if task["spec"]["verifier"] != "python_sandbox"]
        sandbox = SecurePythonSandbox(timeout_s=3.0)
    else:
        raise ValueError("Unknown reviewed benchmark format")
    if not tasks:
        raise ValueError("Reviewed benchmark has no scorable tasks")
    evaluation_journal = RunJournal(root / "evaluation", {
        "schema": "vincent-v11-evaluation-execution-v1", "plan_sha256": expected_sha256,
        "checkpoint_sha256": snapshot["checkpoint_sha256"], "suite_sha256": evaluation["sha256"],
        **({"method": method, "scoring_revision": 2} if current else {}),
    }, **plan["evaluation_journal"])

    if stage == "export":
        summary = evaluation_journal.get("final")
        if summary is None or summary[1]["status"] != "EVALUATION_COMPLETE":
            raise ValueError("Serving export requires complete evaluation")
        return _export_candidate(candidate, tokenizer, root, snapshot, summary[1], expected_sha256)

    candidate = candidate.to(device)

    def score(task):
        rendered = tokenizer.render_chat([{"role": "user", "content": task["prompt"]}], add_generation_prompt=True)
        if len(tokenizer.encode(rendered)) + evaluation["max_new_tokens"] > candidate.max_seq_len:
            raise ValueError("Reviewed evaluation prompt exceeds untruncated context")
        response = candidate.generate(tokenizer, task["prompt"], max_new_tokens=evaluation["max_new_tokens"],
                                      temperature=0.0)
        if benchmark_format == "research-seven-domain":
            row = score_seven_domain_task(task, response["generated_text"])
            return {**row, "score": float(row["passed"])}
        return score_v11_benchmark_task(task, response["generated_text"], sandbox)

    result = run_evaluation_slice(evaluation_journal, tasks, score, budget,
                                  reserve_seconds=plan["reserve_seconds"])
    result.pop("per_task")
    receipt = {**result, "contamination": audit, "plan_sha256": expected_sha256, "method": method,
               "unscored_tasks": unscored, "quality_acceptance": None}
    if current and result["status"] == "EVALUATION_COMPLETE":
        ce = _evaluate_supervision(
            candidate, device, evaluation_journal, {"validation": validation, "heldout": splits["heldout"]},
            budget, reserve_seconds=plan["reserve_seconds"],
        )
        if ce is None:
            receipt["status"] = "EVALUATION_PAUSED"
        else:
            receipt["cross_entropy"] = ce
            if comparison := plan.get("method_comparison"):
                from .v11_release_policy import review_learning_methods

                study = read_pinned_json(_input_path(plan_path.parent, comparison["file"]), comparison["sha256"],
                                         max_bytes=64 * 1024)
                decision = review_learning_methods(study)
                if study["scope"] == "real-model" and (
                    study["parent_sha256"] != plan["parent"]["manifest_sha256"]
                    or study["tokenizer_sha256"] != tokenizer.sha256()
                    or study["corpus_sha256"] != plan["corpus"]["sha256"]
                    or study["heldout_sha256"] != evaluation["sha256"]
                ):
                    raise ValueError("Matched study refers to a different parent, corpus or held-out panel")
                receipt["method_review"] = {**decision, "study_sha256": comparison["sha256"]}
            if evaluation_journal.get("final") is None:
                evaluation_journal.put("final", receipt)
    return {**receipt, "resources": resource_receipt(device, budget)}


@torch.inference_mode()
def _evaluate_supervision(model, device, journal, splits, budget, *, reserve_seconds):
    report = {}
    for name, examples in splits.items():
        nll, tokens = 0.0, 0
        for i, example in enumerate(examples):
            key = f"ce-{name}-{i:08d}"
            previous = journal.get(key)
            if previous is None:
                if budget.remaining() <= reserve_seconds:
                    return None
                ids = torch.tensor([example.input_ids], dtype=torch.long, device=device)
                labels = torch.tensor([example.labels], dtype=torch.long, device=device)
                ce = float(_safe_masked_ce(model(ids)["logits"], labels))
                if not math.isfinite(ce):
                    raise ValueError("Non-finite evaluation cross-entropy")
                row = {"id": example.sample_id, "tokens": example.supervised_tokens, "ce": ce}
                journal.put(key, row)
            else:
                row = previous[1]
                if row["id"] != example.sample_id or row["tokens"] != example.supervised_tokens:
                    raise ValueError("Supervision journal identity mismatch")
            nll += row["tokens"] * row["ce"]
            tokens += row["tokens"]
        report[name] = {"ce": nll / tokens, "tokens": tokens, "records": len(examples)}
    return report


def _export_candidate(model, tokenizer, root, snapshot, evaluation, plan_sha256):
    from .v10_resume import digest
    from .vincent_native.architecture import save_vincent_checkpoint

    export = root / "candidate-export"
    provenance = {
        "vincent_runtime_version": "v11", "release_status": "experimental_candidate",
        "plan_sha256": plan_sha256, "trainer_state_sha256": snapshot["checkpoint_sha256"],
        "evaluation_sha256": digest(evaluation),
    }
    # Reuse an exact committed export after an interrupted readback.
    if not export.exists():
        save_vincent_checkpoint(model, tokenizer, export, extra_provenance=provenance)
    pin = file_sha(export / "provenance_manifest.json")
    manifest = read_pinned_json(export / "provenance_manifest.json", pin, max_bytes=2 * 1024**2)
    if manifest["extra_provenance"] != provenance:
        raise ValueError("Existing serving export belongs to a different experiment")
    for filename, expected in {
        "config.json": manifest["config_sha256"], "tokenizer.json": manifest["tokenizer_file_sha256"],
        "model.safetensors.index.json": manifest["index_sha256"], **manifest["shard_sha256"],
    }.items():
        if Path(filename).name != filename or (export / filename).is_symlink() or file_sha(export / filename) != expected:
            raise ValueError("Candidate export readback failed")
    return {"status": "CANDIDATE_EXPORTED", "manifest_sha256": pin, "promotion_allowed": False,
            "quality_acceptance": None}
