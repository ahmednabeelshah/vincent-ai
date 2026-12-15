"""Unified native learning stages and single-writer V11 journal integration."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
import random
import tempfile

import torch

from vincent.neural_fusion.v10_resume import file_sha
from vincent.neural_fusion.v11_distillation import V11DistillationConfig, fuse_multi_teacher_targets
from vincent.neural_fusion.v11_execution import RunJournal
from .benchmark import digest, verify
from .learning import Confidence, Curriculum, measure, rng_for, task_metrics
from .neural import WorkLimit, WorkMeter


@dataclass(frozen=True)
class Stage:
    method: str
    work_share: int = 1
    replay: bool = False
    curriculum: bool = False

    def __post_init__(self):
        if (self.method not in ("sft", "distill", "rlvr", "self_train")
                or type(self.work_share) is not int or not 1 <= self.work_share <= 16
                or type(self.replay) is not bool or type(self.curriculum) is not bool):
            raise ValueError("invalid reviewed learning stage")


@dataclass
class StudyState:
    event: int = 0
    stage: int = 0
    attempts: int = 0
    updates: int = 0
    positive_rewards: int = 0
    reward_checks: int = 0
    replay_updates: int = 0
    stages: list = field(default_factory=list)
    work: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)


def fuse_training_cache(artifacts, train, tokenizer, max_context):
    if not 2 <= len(artifacts) <= 27:
        raise ValueError("two to 27 reviewed teachers are required")
    by_prompt = {task.prompt: task for task in train}
    for artifact in artifacts:
        for row in artifact.samples:
            task = by_prompt.get(row.prompt)
            if task is None or row.split != "train" or not verify(task, row.target_response):
                raise ValueError("teacher cache row is outside independently verified training inputs")
    cfg = V11DistillationConfig(max_seq_len=max_context, feature_weight=0, relational_weight=0,
                                aux_loss_coef=0, min_mapped_mass=.01, max_samples_per_teacher=512)
    rows, report = fuse_multi_teacher_targets(tokenizer, artifacts, config=cfg)
    by_task = {}
    for row in rows:
        if len(row.active_teachers) < 2:
            continue
        task_id = by_prompt[row.prompt].task_id
        if task_id in by_task:
            raise ValueError("multiple fused target rows for the same training prompt")
        by_task[task_id] = (row, cfg)
    if not by_task:
        raise ValueError("no verified overlapping teacher rows")
    return by_task, report


def _snapshot(policy, state, curriculum, journal, checkpoint_bytes):
    state.event += 1
    path_name = f"step-{state.event:08d}"
    # RunJournal copies and reads back both files in the durable Volume before
    # publishing its completion marker. Local staging is disposable.
    with tempfile.TemporaryDirectory(prefix="vincent-round2-") as scratch:
        path = Path(scratch) / "resume.pt"
        torch.save({
            "schema": "vincent-round2-delta-v1",
            "parameters": {name: tensor.detach().cpu() for name, tensor in policy.trainable.items()},
            "optimizer": policy.optimizer.state_dict(),
            "state": asdict(state),
            "curriculum": asdict(curriculum),
        }, path)
        size = path.stat().st_size
        if not 0 < size <= checkpoint_bytes:
            raise ValueError("Round 2 checkpoint exceeds reviewed file cap")
        sha = file_sha(path)
        path.with_suffix(".sha256.json").write_text(
            '{"schema":"vincent-round2-delta-v1","sha256":"' + sha + '"}', encoding="utf-8"
        )
        journal.put(path_name, {"event": state.event, "bytes": size, "checkpoint_sha256": sha,
                                "stage": state.stage, "attempts": state.attempts,
                                "updates": state.updates}, checkpoint=path)
    return sha


def _restore(policy, journal, checkpoint_bytes):
    if not journal.names():
        return StudyState(), Curriculum(), None
    name = max(journal.names())
    directory, receipt = journal.get(name)
    path = directory / "resume.pt"
    if not 0 < path.stat().st_size == receipt["bytes"] <= checkpoint_bytes:
        raise ValueError("invalid checkpoint byte count")
    doc = torch.load(path, map_location="cpu", weights_only=True)
    if doc["schema"] != "vincent-round2-delta-v1" or doc["parameters"].keys() != policy.trainable.keys():
        raise ValueError("invalid native delta format")
    state = StudyState(**doc["state"])
    if state.event != receipt["event"] or state.stage != receipt["stage"] or name != f"step-{state.event:08d}":
        raise ValueError("checkpoint state differs from completion receipt")
    with torch.no_grad():
        for key, src in doc["parameters"].items():
            target = policy.trainable[key]
            if src.shape != target.shape or src.dtype != target.dtype or not torch.isfinite(src).all().item():
                raise ValueError("invalid native delta tensor")
            target.copy_(src)
    policy.optimizer.load_state_dict(doc["optimizer"])
    return state, Curriculum(**doc["curriculum"]), receipt["checkpoint_sha256"]


def stage_identity(parent_identity, seed, settings, schedule, panel, teachers, device, run_settings):
    return {
        "schema": "vincent-round2-journal-v1",
        "parent": parent_identity, "seed": seed, "settings": asdict(settings),
        "stages": [asdict(stage) for stage in schedule],
        "panels_sha256": digest({split: [asdict(row) for row in rows] for split, rows in panel.items()}),
        "teacher_artifacts": [artifact.artifact_sha256 for artifact in teachers],
        "execution": {"torch": str(torch.__version__), "device": device, **run_settings},
    }


def train_slice(policy, panel, schedule, *, seed, work_cap, max_attempts_per_stage,
                journal, checkpoint_bytes, checkpoint_every, budget, reserve=5, distilled=None):
    """Resume at the latest committed delta with step-local deterministic RNG."""
    if (not schedule or not 1 <= len(schedule) <= 8 or not 5000 <= work_cap <= 10**10
            or not 1 <= max_attempts_per_stage <= 1024 or not 1 <= checkpoint_every <= 128
            or not 0 < reserve < budget.seconds or not 4096 <= checkpoint_bytes < journal.max_bytes):
        raise ValueError("invalid training schedule, checkpoint or invocation bounds")
    train, replay = panel["train"], panel["replay"]
    allowlist = {task.task_id: task for task in train}
    if not train or not replay or allowlist.keys() & {task.task_id for task in replay}:
        raise ValueError("training and replay must be distinct nonempty sets")
    state, curriculum, checkpoint_sha = _restore(policy, journal, checkpoint_bytes)
    if any(key not in allowlist or not verify(allowlist[key], text) for key, text in state.evidence.items()):
        raise ValueError("unverified or contaminated replay state")
    if len(state.stages) != state.stage or not 0 <= state.stage <= len(schedule):
        raise ValueError("invalid stage checkpoint cursor")
    meter = WorkMeter(work_cap, budget, reserve, **state.work)
    paused = False
    shares = sum(item.work_share for item in schedule)
    while state.stage < len(schedule):
        stage = schedule[state.stage]
        end = work_cap * sum(item.work_share for item in schedule[:state.stage+1]) // shares
        meter.cap = end
        rng = random.Random(int(digest([seed, state.stage, state.attempts, "order"])[:16], 16))
        eligible = tuple(task for task in train if distilled and task.task_id in distilled) if stage.method == "distill" else train
        if not eligible:
            raise ValueError("stage has no verified eligible training rows")
        task = curriculum.choose(eligible, rng) if stage.curriculum else rng.choice(eligible)
        anchor = rng.choice(replay) if stage.replay else None
        before = meter.counters()
        stats = None
        try:
            mastery = None
            if stage.curriculum and stage.method in ("sft", "distill"):
                probe = policy.generate(task.prompt, meter, rng_for(policy.device, seed, "mastery", state.stage, state.attempts),
                                        greedy=True)
                mastery = float(policy.reward(task, probe, meter))
            stats = policy.update(stage.method, task, meter,
                                  rng_for(policy.device, seed, "update", state.stage, state.attempts),
                                  replay=anchor, distilled=distilled.get(task.task_id) if distilled else None,
                                  cache=state.evidence)
        except WorkLimit as exc:
            if str(exc) == "invocation":
                # The neural step is transactional. Discard partial accounting
                # from the reproducible work budget; report retry work separately.
                paused = True
                state.work = before
                break
        if stats is not None:
            state.attempts += 1
            state.updates += int(stats["updated"])
            state.replay_updates += int(stats["updated"] and anchor is not None)
            state.positive_rewards += sum(stats["rewards"])
            state.reward_checks += len(stats["rewards"])
            if stage.curriculum:
                if stats["rewards"]:
                    mastery = sum(stats["rewards"]) / len(stats["rewards"])
                if mastery is not None:
                    curriculum.record(task, mastery)
        state.work = meter.counters()
        finished = stats is None or state.attempts >= max_attempts_per_stage
        if finished:
            state.stages.append({"method": stage.method, "attempts": state.attempts, "end_work": meter.used,
                                 "cumulative_updates": state.updates, "curriculum_tier": curriculum.tier})
            state.stage += 1
            state.attempts = 0
        if finished or state.attempts % checkpoint_every == 0:
            checkpoint_sha = _snapshot(policy, state, curriculum, journal, checkpoint_bytes)
    if paused:
        # Save uncommitted successful steps before returning. Repeated no-progress
        # invocations reuse existing durable checkpoints.
        prior = journal.get(max(journal.names())) if journal.names() else None
        persisted = tuple(prior[1][key] for key in ("stage", "attempts", "updates")) if prior else None
        stamp = (state.stage, state.attempts, state.updates)
        if (state.stage or state.attempts) and persisted != stamp:
            checkpoint_sha = _snapshot(policy, state, curriculum, journal, checkpoint_bytes)
    return {"status": "TRAINING_PAUSED" if paused else "TRAINING_COMPLETE",
            "checkpoint_sha256": checkpoint_sha, "stages": state.stages,
            "updates": state.updates, "replay_updates": state.replay_updates, "work": state.work,
            "retry_work_this_invocation": meter.used - state.work.get("used", 0),
            "verified_replay_size": len(state.evidence), "reward_checks": state.reward_checks,
            "positive_rewards": state.positive_rewards}


def evaluate_slice(policy, panel, *, seed, identity, root, bounds, budget, reserve=5, adaptive=False):
    journal = RunJournal(root, identity, **bounds)
    meter = WorkMeter(10**12, budget, reserve)
    all_rows = {}
    calibration = Confidence()
    for split in ("calibration", "retention", "test_a", "test_b"):
        rows = []
        for i, task in enumerate(panel[split]):
            name = f'{split.replace("_", "-")}-{i:08d}'
            prior = journal.get(name)
            if prior is not None:
                row = prior[1]
                if row["id"] != task.task_id:
                    raise ValueError("evaluation record does not match panel")
            else:
                try:
                    row = measure(
                        policy, task, meter, seed, calibration,
                        modes=("adaptive", "fixed") if adaptive and split.startswith("test") else (),
                        include_nll=split == "retention",
                    )
                except WorkLimit:
                    return {"status": "EVALUATION_PAUSED", "phase": split, "scored_in_phase": len(rows)}, all_rows
                journal.put(name, row)
            rows.append(row)
        all_rows[split] = rows
        if split == "calibration":
            calibration = Confidence.fit(rows)
    stats = {split: task_metrics(rows) for split, rows in all_rows.items()}
    stats["test"] = task_metrics(all_rows["test_a"] + all_rows["test_b"])
    return {"status": "EVALUATION_COMPLETE", **stats, "calibration_buckets": calibration.buckets}, all_rows
