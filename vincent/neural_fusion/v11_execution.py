"""Bounded training and evaluation slices for an already admitted Vincent job."""

from dataclasses import asdict
import json
from pathlib import Path
import re
import resource
import shutil
import tempfile
import time
from uuid import uuid4

import torch

from .v10_resume import Budget, canonical, digest, file_sha
from .v11_trainer import V11UnifiedTrainer, host_memory

_METADATA_BYTES = 64 * 1024


class RunJournal:
    """Private append-only records. The provider must grant a single writer per root.

    Publish by creating an empty directory after payload/receipt readback. This
    avoids replacing a checkpoint, depending on directory rename, or treating
    an interrupted marker write as a valid checkpoint.
    """

    def __init__(self, root, identity, *, max_bytes, max_attempts):
        self.root = Path(root)
        self.identity = digest(identity)
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("Invalid journal byte cap")
        if type(max_attempts) is not int or not 1 <= max_attempts <= 4096:
            raise ValueError("Invalid journal attempt cap")
        self.max_bytes = max_bytes
        self.max_attempts = max_attempts
        if self.root.is_symlink():
            raise ValueError("Invalid journal root")
        self.root.mkdir(parents=True, exist_ok=True)
        self._attempts = self._scan()
        self._committed = {}
        self._logical_bytes = 0
        for entry in self._attempts:
            self._logical_bytes += sum(p.stat().st_size for p in self._files(entry).values())
            if (entry / "complete").is_dir():
                name = entry.name.split(".")[0]
                if name in self._committed:
                    raise ValueError("Conflicting completed journal attempts")
                self._committed[name] = entry
        if self._logical_bytes > self.max_bytes:
            raise ValueError("Journal byte cap exceeded")

    def _scan(self):
        entries = sorted(self.root.iterdir())
        if len(entries) > self.max_attempts:
            raise ValueError("Journal attempt cap exceeded")
        for entry in entries:
            if not re.fullmatch(r"[a-z0-9-]{1,48}\.[a-f0-9]{32}", entry.name):
                raise ValueError("Invalid journal attempt")
            if entry.is_symlink() or not entry.is_dir():
                raise ValueError("Invalid journal member")
        return entries

    @staticmethod
    def _files(entry):
        files = {}
        for p in entry.iterdir():
            if p.is_symlink():
                raise ValueError("Linked journal member")
            if p.name == "complete" and p.is_dir() and not list(p.iterdir()):
                continue
            if p.name not in {"receipt.json", "resume.pt", "resume.sha256.json"} or not p.is_file():
                raise ValueError("Invalid journal file")
            files[p.name] = p
        return files

    def logical_bytes(self):
        return self._logical_bytes

    def _read(self, entry):
        files = self._files(entry)
        receipt = files["receipt.json"]
        if not 0 < receipt.stat().st_size <= _METADATA_BYTES:
            raise ValueError("Invalid journal receipt size")
        doc = json.loads(receipt.read_bytes())
        expected = doc["files"]
        if doc["identity"] != self.identity or doc["name"] != entry.name.split(".")[0]:
            raise ValueError("Journal identity mismatch")
        payloads = {name: p for name, p in files.items() if name != "receipt.json"}
        if expected.keys() != payloads.keys():
            raise ValueError("Journal payload inventory mismatch")
        for name, p in payloads.items():
            n = p.stat().st_size
            if not 0 < n <= self.max_bytes or expected[name] != [n, file_sha(p)]:
                raise ValueError("Journal payload integrity mismatch")
        return doc["result"]

    def names(self):
        return set(self._committed)

    def get(self, name):
        entry = self._committed.get(name)
        return (entry, self._read(entry)) if entry is not None else None

    def put(self, name, result, *, checkpoint=None):
        if not re.fullmatch(r"[a-z0-9-]{1,48}", name):
            raise ValueError("Invalid journal record name")
        if len(self._attempts) >= self.max_attempts or name in self._committed:
            raise ValueError("Journal record already committed or attempt cap reached")
        sources = {} if checkpoint is None else {
            "resume.pt": checkpoint, "resume.sha256.json": checkpoint.with_suffix(".sha256.json"),
        }
        files = {name: [p.stat().st_size, file_sha(p)] for name, p in sources.items()}
        receipt = canonical({"identity": self.identity, "name": name, "files": files, "result": result})
        needed = len(receipt) + sum(n for n, _ in files.values())
        if len(receipt) > _METADATA_BYTES or self.logical_bytes() + needed > self.max_bytes:
            raise ValueError("Journal logical byte cap reached")
        entry = self.root / f"{name}.{uuid4().hex}"
        entry.mkdir()
        self._attempts.append(entry)
        try:
            for filename, source in sources.items():
                with source.open("rb") as src, (entry / filename).open("xb") as dest:
                    shutil.copyfileobj(src, dest, 1024 * 1024)
            with (entry / "receipt.json").open("xb") as f:
                f.write(receipt)
            self._read(entry)
            (entry / "complete").mkdir()
            self._committed[name] = entry
        finally:
            self._logical_bytes += sum(p.stat().st_size for p in self._files(entry).values())
        return entry


def resource_receipt(device, budget):
    """Process lifetime RSS and invocation allocator peaks. Values are bytes."""
    report = {
        "elapsed_seconds": round(budget.clock() - budget.start, 3),
        "driver_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "host": host_memory(),
        "cuda": None,
    }
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        free, total = torch.cuda.mem_get_info(device)
        report["cuda"] = {
            "allocator_peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "allocator_peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "device_free_bytes_at_sample": free,
            "device_total_bytes": total,
        }
    return report


def training_identity(plan, config, tokenizer, hardware, train, replay, heldout):
    # Hash one row at a time to avoid materializing a second fused corpus.
    rows = [[digest(asdict(row)) for row in split] for split in (train, replay, heldout)]
    return {
        "schema": "vincent-v11-training-execution-v1",
        "plan": plan,
        "config": asdict(config),
        "tokenizer": tokenizer.sha256(),
        "splits": [digest(split) for split in rows],
        "execution": {
            "device": config.device_policy, "torch": str(torch.__version__),
            "gpu_name": hardware.gpu_name if config.device_policy == "cuda" else None,
            "bf16": config.device_policy == "cuda" and hardware.bf16_supported and config.distillation.use_bf16_autocast,
        },
    }


def run_training_slice(
    trainer: V11UnifiedTrainer, *, journal, train, replay, heldout, budget,
    checkpoint_every, checkpoint_max_bytes, reserve_seconds,
):
    """Recover the latest committed step and use the same global schedule."""
    if trainer.config.dry_run or trainer.config.checkpoint_every:
        raise ValueError("Execution slices own checkpoint cadence")
    if checkpoint_every < 1 or not 0 < reserve_seconds < budget.seconds:
        raise ValueError("Invalid training slice bounds")
    if not 0 < checkpoint_max_bytes < journal.max_bytes:
        raise ValueError("Invalid checkpoint byte cap")
    if trainer.global_step != 0:
        raise ValueError("Execution slices require a fresh trainer")
    snapshots = sorted(name for name in journal.names() if name.startswith("step-"))
    persisted = 0
    if snapshots:
        directory, receipt = journal.get(snapshots[-1])
        if (directory / "resume.pt").stat().st_size > checkpoint_max_bytes:
            raise ValueError("Committed snapshot exceeds checkpoint byte cap")
        persisted = trainer.load_resume_checkpoint(directory / "resume.pt")
        if snapshots[-1] != f"step-{persisted:08d}" or receipt["step"] != persisted:
            raise ValueError("Committed snapshot step mismatch")

    if persisted == trainer.distill_cfg.steps:
        return {"status": "TRAINING_REUSED", "step": persisted, "checkpoint": receipt}

    def save(step):
        nonlocal persisted
        with tempfile.TemporaryDirectory(prefix="vincent-v11-") as tmp:
            checkpoint = Path(tmp) / "resume.pt"
            meta = trainer.save_resume_checkpoint(checkpoint, max_bytes=checkpoint_max_bytes)
            result = {"step": step, "checkpoint_sha256": meta["sha256"], "bytes": meta["bytes"],
                      "resources": resource_receipt(trainer.device, budget)}
            journal.put(f"step-{step:08d}", result, checkpoint=checkpoint)
        persisted = step

    def on_step_completed(step):
        if step % checkpoint_every == 0:
            save(step)

    _, result = trainer.fit(
        train, replay_examples=replay, heldout_examples=heldout,
        should_pause=lambda: budget.remaining() <= reserve_seconds,
        on_step_completed=on_step_completed,
    )
    if trainer.global_step > persisted:
        save(trainer.global_step)
    return {**result, "checkpoint_step": persisted, "journal_logical_bytes": journal.logical_bytes(),
            "resources": resource_receipt(trainer.device, budget)}


def run_evaluation_slice(journal, tasks, score, budget, *, reserve_seconds):
    """Resume an immutable ordered benchmark and retain compact per-item scores."""
    if not tasks or len({task["id"] for task in tasks}) != len(tasks):
        raise ValueError("Evaluation tasks must have distinct IDs")
    if not 0 < reserve_seconds < budget.seconds:
        raise ValueError("Invalid evaluation slice bounds")
    identity = digest(tasks)
    results = []
    for i, task in enumerate(tasks):
        name = f"item-{i:08d}"
        prior = journal.get(name)
        if prior is not None:
            row = prior[1]
            if row["tasks_sha256"] != identity or row["id"] != task["id"]:
                raise ValueError("Evaluation checkpoint identity mismatch")
        else:
            if budget.remaining() <= reserve_seconds:
                break
            started = budget.clock()
            measured = score(task)
            if measured["id"] != task["id"] or type(measured["passed"]) is not bool:
                raise ValueError("Invalid evaluation score identity")
            row = {"tasks_sha256": identity, "id": task["id"], "passed": measured["passed"],
                   "score": measured["score"], "elapsed_seconds": budget.clock() - started}
            journal.put(name, row)
        results.append(row)
    return {"status": "EVALUATION_COMPLETE" if len(results) == len(tasks) else "EVALUATION_PAUSED",
            "tested": len(results), "total": len(tasks), "passed": sum(r["passed"] for r in results),
            "tasks_sha256": identity, "per_task": results, "promotion_allowed": False}
