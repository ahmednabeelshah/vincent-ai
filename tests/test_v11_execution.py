from dataclasses import asdict
import json
from pathlib import Path

import pytest
import torch

from tests.test_v10_joint import _model as _expanded_model
from tests.test_v11_distillation import _make_word_teacher, _toy_model_and_tokenizer
from vincent.neural_fusion import v11_databricks
from vincent.neural_fusion.v10_cached_baseline import cached_outputs
from vincent.neural_fusion.v10_resume import Budget, Store, file_sha
from vincent.neural_fusion.v11_distillation import V11DistillationConfig, fuse_multi_teacher_targets
from vincent.neural_fusion.v11_execution import (
    RunJournal, run_evaluation_slice, run_training_slice, training_identity,
)
from vincent.neural_fusion.v11_job_inputs import load_private_parent, load_teacher_artifact
from vincent.neural_fusion.v11_trainer import V11TrainerConfig, V11UnifiedTrainer
from vincent.neural_fusion.vincent_native.architecture import save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint


class Clock:
    now = 0

    def __call__(self):
        return self.now


def test_resume_matches_uninterrupted_training(tmp_path, monkeypatch):
    model, tok = _toy_model_and_tokenizer(seed=71)
    samples = [
        ("t1", "train", "Compute margin for alpha.", "Margin 10"),
        ("t2", "train", "Compute funding for beta.", "Funding 20"),
        ("r1", "replay", "Check existing collateral.", "Buffer 50"),
    ]
    teacher = _make_word_teacher("source", "org/a", "a" * 40, samples, hidden_dim=12)
    dcfg = V11DistillationConfig(steps=4, batch_size=2, max_seq_len=96, seed=22)
    config = V11TrainerConfig(distillation=dcfg, use_reasoning_aux_heads=False)
    examples, _ = fuse_multi_teacher_targets(tok, [teacher], config=dcfg)
    inputs = {"train": [r for r in examples if r.split == "train"],
              "replay": [r for r in examples if r.split == "replay"], "heldout": []}

    def new_trainer():
        torch.manual_seed(204)
        return V11UnifiedTrainer(model, tok, config, teacher_dims={"source": 12})

    uninterrupted = new_trainer()
    uninterrupted.fit(inputs["train"], replay_examples=inputs["replay"])
    initial = new_trainer()
    identity = training_identity("test", config, tok, initial.hw, **inputs)

    def open_journal():
        return RunJournal(tmp_path / "training", identity, max_bytes=48 * 1024**2, max_attempts=8)

    journal = open_journal()
    clock = Clock()
    common = {"journal": journal, "checkpoint_every": 2, "checkpoint_max_bytes": 16 * 1024**2,
              "reserve_seconds": 1, **inputs}
    actual_step = initial.optimizer.step

    def step_and_advance(*args, **kwargs):
        value = actual_step(*args, **kwargs)
        clock.now += 5
        return value

    monkeypatch.setattr(initial.optimizer, "step", step_and_advance)
    first = run_training_slice(initial, budget=Budget(11, clock=clock), **common)
    assert first["status"] == "UNIFIED_TRAINING_PAUSED"
    assert first["checkpoint_step"] == 2
    assert first["resources"]["cuda"] is None
    interrupted_dir = journal.root / ("step-00000003." + "a" * 32)
    interrupted_dir.mkdir()
    (interrupted_dir / "resume.pt").write_bytes(b"interrupted")

    common["journal"] = open_journal()
    resumed = new_trainer()
    final = run_training_slice(resumed, budget=Budget(11, clock=clock), **common)
    assert final["checkpoint_step"] == 4 and final["steps_applied_in_call"] == 2
    for key, value in uninterrupted.student.state_dict().items():
        torch.testing.assert_close(resumed.student.state_dict()[key], value, atol=0, rtol=0)
    for left, right in zip(uninterrupted.optimizer.state.values(), resumed.optimizer.state.values()):
        for key in left:
            torch.testing.assert_close(left[key], right[key], atol=0, rtol=0)
    assert run_training_slice(new_trainer(), budget=Budget(11, clock=clock), **common)["status"] == "TRAINING_REUSED"
    directory, _ = common["journal"].get("step-00000004")
    with (directory / "resume.pt").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="integrity"):
        run_training_slice(new_trainer(), budget=Budget(11, clock=clock), **common)


def test_evaluation_resumes_without_rescoring_and_binds_order(tmp_path):
    clock = Clock()
    journal = RunJournal(tmp_path / "eval", {"candidate": "a"}, max_bytes=4096, max_attempts=8)
    tasks = [{"id": str(i)} for i in range(3)]
    measured = []

    def score(task):
        measured.append(task["id"])
        clock.now += 5
        return {**task, "passed": True, "score": 1.0}

    partial = run_evaluation_slice(journal, tasks, score, Budget(6, clock=clock), reserve_seconds=1)
    assert partial["tested"] == 1 and partial["status"] == "EVALUATION_PAUSED"
    with pytest.raises(ValueError, match="identity"):
        run_evaluation_slice(journal, tasks[::-1], score, Budget(11, clock=clock), reserve_seconds=1)
    complete = run_evaluation_slice(journal, tasks, score, Budget(11, clock=clock), reserve_seconds=1)
    assert complete["status"] == "EVALUATION_COMPLETE" and complete["passed"] == 3
    assert measured == ["0", "1", "2"]
    with pytest.raises(ValueError, match="byte cap"):
        journal.put("overflow", {"payload": "x" * 4096})


@pytest.mark.parametrize("expanded", [False, True])
def test_private_parent_and_external_teacher_manifest(tmp_path, expanded):
    model, tok = _expanded_model()[:2] if expanded else _toy_model_and_tokenizer(seed=72)
    source, private = tmp_path / "source", tmp_path / "private"
    save_vincent_checkpoint(model, tok, source)
    receipt = preserve_private_checkpoint(source, private)
    restored, restored_tok, _ = load_private_parent(private, receipt["manifest_sha256"])
    assert restored_tok.sha256() == tok.sha256()
    for key, value in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], value, atol=0, rtol=0)

    art = _make_word_teacher("source", "org/a", "a" * 40,
                             [("t", "train", "Compute margin for alpha.", "Margin 10")], hidden_dim=12)
    document = {"schema": "vincent-v11-offline-teacher-v1", **asdict(art)}
    if document["spec"]["id_to_bytes"] is not None:
        document["spec"]["id_to_bytes"] = {k: v.hex() for k, v in document["spec"]["id_to_bytes"].items()}
    path = tmp_path / "teacher.json"
    path.write_text(json.dumps(document))
    pin = file_sha(path)
    assert load_teacher_artifact(path, pin, V11DistillationConfig()).artifact_sha256 == art.artifact_sha256
    document["samples"][0]["expected_answer"] = "changed"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="checksum"):
        load_teacher_artifact(path, pin, V11DistillationConfig())


def test_v10_cache_reuses_length_order_and_refuses_write(tmp_path):
    _, tok = _toy_model_and_tokenizer(seed=73)
    tasks = [{"prompt": p} for p in ("a long prompt with many words", "x", "tiny", "a middle sized prompt", "yz")]
    lengths = [len(tok.encode(tok.render_chat([{"role": "user", "content": t["prompt"]}],
                                               add_generation_prompt=True))) for t in tasks]
    order = sorted(range(len(tasks)), key=lambda i: (lengths[i], i))
    store = Store(tmp_path / "v10", {"candidate": "a"})
    expected = []
    for i in range(len(tasks)):
        ids = tok.encode(str(i))
        expected.append({"generated_ids": ids, "generated_text": tok.decode(ids, skip_special_tokens=True)})
    store.put_json("fixed-0000", [expected[i] for i in order[:4]])
    store.put_json("fixed-0004", [expected[i] for i in order[4:]])
    read_only = Store(store.root, {"candidate": "a"}, read_only=True)
    assert cached_outputs(read_only, "fixed", tasks, tok) == expected
    with pytest.raises(PermissionError):
        read_only.put_json("new", {})
    with pytest.raises(FileNotFoundError):
        Store(Path(tmp_path) / "missing", {}, read_only=True)
    assert not (tmp_path / "missing").exists()


def test_checkpoint_stream_cap_preserves_prior_file(tmp_path):
    model, tok = _toy_model_and_tokenizer(seed=74)
    trainer = V11UnifiedTrainer(model, tok)
    path = tmp_path / "resume.pt"
    original = trainer.save_resume_checkpoint(path)
    with pytest.raises((ValueError, RuntimeError)):
        trainer.save_resume_checkpoint(path, max_bytes=256)
    assert file_sha(path) == original["sha256"]
    assert trainer.load_resume_checkpoint(path) == 0


@pytest.mark.parametrize("teacher_format", ["core", "top_k_logits", "sequence_level"])
def test_databricks_job_entrypoint_cpu_integration(tmp_path, monkeypatch, teacher_format):
    monkeypatch.setattr(v11_databricks, "_VOLUMES_ROOT", tmp_path)
    model, tok, _ = _expanded_model()
    staging, parent = tmp_path / "local", tmp_path / "original-v10"
    save_vincent_checkpoint(model, tok, staging)
    receipt = preserve_private_checkpoint(staging, parent)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    teacher = _make_word_teacher(
        "source", "org/a", "a" * 40, [("first", "train", "Calculate the margin for 10 units.", "Margin 10")]
    )
    targets = inputs / "teacher.json"
    if teacher_format == "core":
        targets.write_text(json.dumps({"schema": "vincent-v11-offline-teacher-v1", **asdict(teacher)}))
        teacher_entry = {"file": targets.name, "sha256": file_sha(targets)}
    else:
        from vincent.v11_research.teacher_cache import (
            CACHED_TEACHER_SCHEMA, CachedTeacherRow, CachedTeacherShard, TeacherLineage,
            compute_shard_sha256, save_cached_teacher_shard,
        )
        from vincent.v11_research.torch_v11_adapter import load_reviewed_cached_artifact

        spec = teacher.spec
        source = teacher.samples[0]
        lineage = TeacherLineage(
            teacher_id=spec.teacher_id, source_repo="zai-org/GLM-5", source_revision=spec.revision,
            declared_license="mit", verified_license_receipt_sha256="c" * 64,
            admitted=True, lineage_origin="reviewed_ci_fixture", supervision_mode=teacher_format,
            vocab_size=spec.vocab_size, tokenizer_sha256=spec.tokenizer_sha256,
            whitespace_style=spec.whitespace_style, id_to_token=spec.id_to_token,
        )
        use_logits = teacher_format == "top_k_logits"
        row = CachedTeacherRow(
            sample_id=source.sample_id, domain="mathematics", split=source.split,
            prompt=source.prompt, teacher_response=source.target_response, verifier_passed=True,
            teacher_byte_spans=source.teacher_byte_spans if use_logits else (),
            step_token_ids=tuple(d.token_ids for d in source.step_distributions) if use_logits else (),
            step_token_probs=tuple(d.probs for d in source.step_distributions) if use_logits else (),
        )
        shard = CachedTeacherShard(CACHED_TEACHER_SCHEMA, lineage, (row,), compute_shard_sha256(lineage, (row,)))
        save_cached_teacher_shard(shard, targets)
        target_sha = file_sha(targets)
        with pytest.raises(ValueError, match="rights"):
            load_reviewed_cached_artifact(targets, target_sha, "a" * 64, V11DistillationConfig())
        artifact = load_reviewed_cached_artifact(targets, target_sha, "c" * 64, V11DistillationConfig())
        examples, audit = fuse_multi_teacher_targets(tok, [artifact], config=V11DistillationConfig())
        assert examples and examples[0].supervised_tokens > 0
        if not use_logits:
            assert audit["total_active_kd_positions"] == 0
        teacher_entry = {"format": "research-cache", "file": targets.name, "sha256": target_sha,
                         "license_receipt_sha256": "c" * 64}
    tasks = inputs / "suite.json"
    tasks.write_text(json.dumps([{
        "id": "arith-01", "domain": "math_and_logic",
        "prompt": "What is the number x in 2x = 4?",
        "spec": {"verifier": "exact_math", "linear_equation": {"a": 2, "b": 0, "c": 4}},
    }]))
    evaluation = {"file": tasks.name, "sha256": file_sha(tasks), "max_new_tokens": 2}
    if teacher_format != "core":
        tasks.write_text(json.dumps([
            {"id": "a01", "domain": "mathematics", "prompt": "What is two plus two?",
             "verifier": {"type": "exact_math", "expected": 4}},
            {"id": "c01", "domain": "coding", "prompt": "Write a function that returns 4.",
             "verifier": {"type": "python_sandbox"}},
        ]))
        evaluation.update(format="research-seven-domain", sha256=file_sha(tasks))
    root = tmp_path / "v11-integration"
    plan = inputs / "plan.json"
    plan.write_text(json.dumps({
        "schema": "vincent-v11-reviewed-job-v1",
        "experiment_id": "integration",
        "invocation_seconds": 30,
        "reserve_seconds": 1,
        "device": "cpu",
        "parent": {"path": str(parent), "manifest_sha256": receipt["manifest_sha256"]},
        "journal_root": str(root),
        "teachers": [teacher_entry],
        "distillation": {"seed": 1, "steps": 1, "max_seq_len": 96},
        "memory_cap_gib": 1,
        "checkpoint_every": 1,
        "checkpoint_max_bytes": 16 * 1024**2,
        "training_journal": {"max_bytes": 32 * 1024**2, "max_attempts": 3},
        "evaluation_journal": {"max_bytes": 64 * 1024, "max_attempts": 3},
        "evaluation": evaluation,
    }))
    pin = file_sha(plan)
    preflight = v11_databricks.run_job(plan, pin, "preflight")
    assert preflight["status"] == "DRY_RUN_PREFLIGHT_OK" and not root.exists()
    with pytest.raises(ValueError, match="existing training records"):
        v11_databricks.run_job(plan, pin, "evaluate")
    result = v11_databricks.run_job(plan, pin, "train")
    assert result["checkpoint_step"] == 1
    assert v11_databricks.run_job(plan, pin, "train")["status"] == "TRAINING_REUSED"
    result = v11_databricks.run_job(plan, pin, "evaluate")
    assert result["status"] == "EVALUATION_COMPLETE" and result["tested"] == 1
    assert result["quality_acceptance"] is None
    assert result["unscored_tasks"] == ([] if teacher_format == "core" else ["c01"])
    assert file_sha(parent / "provenance_manifest.json") == receipt["manifest_sha256"]
