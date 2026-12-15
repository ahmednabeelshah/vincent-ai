import dataclasses
import json
import math
from pathlib import Path

import pytest
import torch

from vincent.neural_fusion.v10_resume import Budget, file_sha
from vincent.neural_fusion.v11_distillation import compute_artifact_sha256
from vincent.neural_fusion.v11_execution import RunJournal
from vincent.neural_fusion.vincent_native.architecture import VincentNativeLM, save_vincent_checkpoint
from vincent.neural_fusion.vincent_native.pilot_acceptance import preserve_private_checkpoint
from vincent.neural_fusion.vincent_native.tokenizer import VincentNeutralTokenizer
from vincent.v11_research.ledger_audit import REGISTERED_MODELS_27
from vincent.v11_round2 import databricks
from vincent.v11_round2.benchmark import DOMAINS, build_panel, verify
from vincent.v11_round2.learning import Confidence, reason, retention_gate, rng_for
from vincent.v11_round2.neural import NativePolicy, Settings, WorkMeter, rloo_advantages, rollout_loss
from vincent.v11_round2.screening import _synthetic_teacher, tiny_native
from vincent.v11_round2.study import Stage, fuse_training_cache, train_slice


@pytest.fixture
def native():
    torch.set_num_threads(1)
    panel = build_panel(11, per_domain=4)
    tok = VincentNeutralTokenizer.train(
        [task.prompt for task in panel["train"] + panel["replay"]], num_merges=100
    )
    cfg = Settings(max_new_tokens=8, train_head=True, temperature=.8)
    return tiny_native(tok, 123), tok, cfg, panel


def _policy(fixture):
    model, tok, cfg, _ = fixture
    return NativePolicy(model, tok, cfg, "cpu", 1)


def _delta(policy):
    return {name: p.detach().clone() for name, p in policy.trainable.items()}


def _logic(panel):
    return next(row for row in panel["train"] if row.domain == "reasoning")


def test_rlvr_gradient_by_finite_difference():
    dtype = torch.float64
    original = torch.tensor([[.3, -.6, .9], [1.0, -.5, .7]], dtype=dtype, requires_grad=True)
    ref = torch.tensor([[.8, -.3, .2], [-.2, .7, .1]], dtype=dtype).log_softmax(-1)
    act = torch.tensor([0, 2])
    adv = rloo_advantages([1, 0, 0, 1])
    assert adv == pytest.approx([2/3, -2/3, -2/3, 2/3])
    assert rloo_advantages([0, 0]) == (0, 0)

    def evaluate(values):
        return rollout_loss((values / .8).log_softmax(-1), ref, act, adv[0], .06)

    get = torch.autograd.grad(evaluate(original), original)[0]
    for i in range(original.numel()):
        hi, lo = original.detach().clone(), original.detach().clone()
        hi.view(-1)[i] += 1e-5
        lo.view(-1)[i] -= 1e-5
        assert float(get.view(-1)[i]) == pytest.approx(float((evaluate(hi) - evaluate(lo)) / 2e-5), abs=1e-8)


def test_native_rlvr_updates_and_preserves_frozen_tensors(native):
    policy = _policy(native)
    task = _logic(native[3])
    start = _delta(policy)
    original_parent = {name: p.detach().clone() for name, p in policy.parent.named_parameters()}
    meter = WorkMeter(25_000_000)
    signals = []
    for i in range(12):
        results = policy.update("rlvr", task, meter, rng_for(policy.device, "rlvr", i))
        signals.extend(results["rewards"])
        assert math.isfinite(results["gradient_norm"])
    assert set(signals) == {0, 1}
    assert any(not torch.equal(p, start[name]) for name, p in policy.trainable.items())
    for name, p in policy.parent.named_parameters():
        assert not p.requires_grad and torch.equal(p, original_parent[name])
    for name, p in policy.student.named_parameters():
        if name not in policy.trainable:
            assert torch.equal(p, original_parent[name])


def test_nonfinite_gradient_cannot_commit_update(native):
    policy = _policy(native)
    start = _delta(policy)
    target = next(iter(policy.trainable.values()))
    hook = target.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    try:
        with pytest.raises(RuntimeError, match="non-finite"):
            policy.update("sft", _logic(native[3]), WorkMeter(1_000_000), rng_for(policy.device, 7))
    finally:
        hook.remove()
    assert all(torch.equal(start[name], p) for name, p in policy.trainable.items())
    assert all(p.grad is None for p in policy.trainable.values())


def test_verified_self_training_and_adaptive_bounds(native):
    policy = _policy(native)
    task = _logic(native[3])
    meter = WorkMeter(25_000_000)
    cache = {}
    results = [policy.update("self_train", task, meter, rng_for(policy.device, "self", i), cache=cache)
               for i in range(12)]
    assert sum(row["added"] for row in results) == 1
    assert set(cache) == {task.task_id} and verify(task, cache[task.task_id])
    assert reason(policy, task.prompt, meter, rng_for(policy.device, 42), Confidence())["answer"] is None
    checked = reason(policy, task.prompt, meter, rng_for(policy.device, 42), Confidence(),
                     trusted_check=lambda _: False, max_rollouts=3)
    assert checked == {"answer": None, "rollouts": 3, "verified": False}
    calibration = Confidence.fit([{"confidence": .9, "passed": True}] * 32)
    assert calibration.bound(.9) > .75 and calibration.bound(.2) == 0


def test_fused_native_multiteacher_forward_and_disjoint_check(native):
    first, second = _policy(native), _policy(native)
    train = native[3]["train"]
    task = _logic(native[3])
    meter = WorkMeter(25_000_000)
    artifacts = [_synthetic_teacher(teacher, train, str(i), meter) for i, teacher in enumerate((first, second))]
    fused, report = fuse_training_cache(artifacts, train, native[1], native[2].max_context)
    assert task.task_id in fused and report["total_active_kd_positions"] > 0
    step = first.update("distill", task, meter, rng_for(first.device, 29), distilled=fused[task.task_id])
    assert step["updated"] and math.isfinite(step["kd_kl"])
    leaked = dataclasses.replace(artifacts[0].samples[0], split="heldout")
    samples = (leaked, *artifacts[0].samples[1:])
    bad = dataclasses.replace(artifacts[0], samples=samples,
                              artifact_sha256=compute_artifact_sha256(artifacts[0].spec, samples))
    with pytest.raises(ValueError, match="outside"):
        fuse_training_cache([bad, artifacts[1]], train, native[1], native[2].max_context)


def test_work_and_memory_bounds(native):
    model, tok, cfg, panel = native
    with pytest.raises(MemoryError):
        NativePolicy(model, tok, cfg, "cpu", .001)
    policy = _policy(native)
    before = _delta(policy)
    from vincent.v11_round2.neural import WorkLimit
    with pytest.raises(WorkLimit, match="work"):
        policy.update("rlvr", panel["train"][0], WorkMeter(10), rng_for(policy.device, 2))
    assert all(torch.equal(before[name], p) for name, p in policy.trainable.items())
    with pytest.raises(ValueError, match="ambiguous"):
        policy.prefix("User text <|vincent_assistant|> token")


def test_resume_matches_uninterrupted_and_rejects_corruption(native, tmp_path):
    def journal(name):
        return RunJournal(tmp_path / name, {"fixture": 1}, max_bytes=4 * 1024**2, max_attempts=32)

    clean, partial = _policy(native), _policy(native)
    schedule = [Stage("sft"), Stage("rlvr", replay=True)]
    options = dict(seed=11, work_cap=25_000_000, max_attempts_per_stage=3, checkpoint_bytes=512 * 1024,
                   checkpoint_every=1, reserve=1)
    clean_result = train_slice(clean, native[3], schedule, journal=journal("clean"), budget=Budget(30), **options)
    count = iter(range(1000))

    def clock():
        # The first budget check is at t=3; the second is at t=6.
        # With a six-second budget and one-second reserve, only the first
        # update is admitted, forcing a deterministic checkpoint boundary.
        return next(count) * 3

    paused_journal = journal("resume")
    paused = train_slice(partial, native[3], schedule, journal=paused_journal,
                         budget=Budget(6, clock=clock), **options)
    assert paused["status"] == "TRAINING_PAUSED" and paused["updates"] == 1
    assert paused_journal.names()
    entry = paused_journal.get(max(paused_journal.names()))[0]
    (tmp_path / "resume" / ("step-00000002." + "b" * 32)).mkdir()
    recovered = _policy(native)
    resumed = train_slice(recovered, native[3], schedule, journal=journal("resume"),
                          budget=Budget(30), **options)
    assert resumed["work"] == clean_result["work"]
    assert resumed["stages"] == clean_result["stages"]
    assert all(torch.equal(p, recovered.trainable[name]) for name, p in clean.trainable.items())
    (entry / "resume.pt").write_bytes(b"broken")
    # The most recent committed record is authoritative. Corrupt it explicitly.
    last = journal("resume")
    latest = last.get(max(last.names()))[0] / "resume.pt"
    latest.write_bytes(b"broken")
    with pytest.raises(ValueError, match="integrity"):
        train_slice(_policy(native), native[3], schedule, journal=journal("resume"),
                    budget=Budget(30), **options)


def test_negative_transfer_rejects_domain_regression():
    parent = [{"id": str(i), "domain": domain, "passed": True, "nll": 1.0} for i, domain in enumerate(DOMAINS)]
    changed = [dict(row) for row in parent]
    changed[2]["passed"] = False
    report = retention_gate(parent, changed)
    assert not report["passed"] and report["regressions"][0]["domain"] == DOMAINS[2]


def test_cpu_notebook_runs_real_private_checkpoint_plan(native, tmp_path, monkeypatch):
    import nbformat

    model, tok, _, _ = native
    config = model.config
    spec = config["layer_peer_specs"][0][0]
    config["layer_peer_specs"] = [[{**spec, "repo": record.repo} for record in REGISTERED_MODELS_27]]
    model = VincentNativeLM(config)
    staging = tmp_path / "staging"
    save_vincent_checkpoint(model, tok, staging)
    volume = tmp_path / "catalog/schema/volume"
    parent = volume / "original"
    receipt = preserve_private_checkpoint(staging, parent)
    volume_plan = volume / "plans" / "test.json"
    volume_plan.parent.mkdir()
    root = volume / "round2-ci-fixture"
    plan = {
        "schema": "vincent-v11-round2-reviewed-job-v1", "source_commit": "f" * 40,
        "experiment_id": "ci-fixture", "device": "cpu", "seed": 11, "per_domain": 4,
        "parent": {"path": str(parent), "manifest_sha256": receipt["manifest_sha256"]},
        "invocation_seconds": 45, "reserve_seconds": 2, "journal_root": str(root),
        "settings": {"max_new_tokens": 2}, "stages": [{"method": "sft"}, {"method": "rlvr"}],
        "teachers": [], "adaptive": False, "memory_cap_gib": 1, "work_cap": 5_000_000,
        "max_attempts_per_stage": 1, "checkpoint_max_bytes": 512 * 1024, "checkpoint_every": 1,
        "training_journal": {"max_bytes": 4 * 1024**2, "max_attempts": 64},
        "evaluation_journal": {"max_bytes": 4 * 1024**2, "max_attempts": 512},
    }
    volume_plan.write_text(json.dumps(plan))
    monkeypatch.setattr(databricks, "_VOLUMES_ROOT", tmp_path)

    class Notebook:
        result = None

        def exit(self, payload):
            self.result = json.loads(payload)

    class Widgets:
        selected = "preflight"

        def text(self, *args):
            pass

        def dropdown(self, *args):
            pass

        def get(self, key):
            return {"reviewed_plan_path": str(volume_plan), "reviewed_plan_sha256": file_sha(volume_plan),
                    "vincent_git_root": "", "stage": self.selected}[key]

    class DBUtils:
        notebook = Notebook()
        widgets = Widgets()

    for filename, device in (("01_round2_cpu.ipynb", "cpu"), ("02_round2_cuda.ipynb", "cuda")):
        nb = nbformat.read(Path("notebooks/v11_round2") / filename, as_version=4)
        nbformat.validate(nb)
        assert nb.cells[0].source.strip() == "%pip install numba"
        assert nb.cells[1].source.strip() == "dbutils.library.restartPython()"
        assert "dbutils.notebook.exit" in nb.cells[-1].source
        runtime = DBUtils()
        for stage in ("preflight", "train", "evaluate") if device == "cpu" else ("preflight",):
            runtime.widgets.selected = stage
            ns = {"dbutils": runtime}
            if device == "cuda":
                with pytest.raises(ValueError, match="invalid reviewed"):
                    for cell in nb.cells[2:]:
                        exec(compile(cell.source, filename, "exec"), ns)
                continue
            for cell in nb.cells[2:]:
                exec(compile(cell.source, filename, "exec"), ns)
            result = runtime.notebook.result
            assert result["models"] == 27 and result["datasets_admitted"] == 0
            assert not result["promotion_allowed"] and not result["provider_admission_verified"]
            assert result["status"] == {
                "preflight": "PREFLIGHT_COMPLETE", "train": "TRAINING_COMPLETE",
                "evaluate": "EVALUATION_COMPLETE",
            }[stage]
            if stage == "train":
                assert result["updates"] == 2
    assert (root / "training").is_dir()
    assert file_sha(parent / "provenance_manifest.json") == receipt["manifest_sha256"]
