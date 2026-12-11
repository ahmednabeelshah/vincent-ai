"""Entry point used by the owner-run V6 notebook (vincent.quant.training V6 builder).

Flow (all scoring is executed checks; no LLM judge):
  1. `record_replies(generate, eval_set, path)` -- run the model (base with the adapter disabled, then the
     candidate) on the FROZEN TEST set and record raw replies. Prompts are built exactly as runner.score_unit does.
  1b. `record_losses(loss, eval_set, path)` -- assistant-only loss of each item's reference solution (prompt + reference
     reply) under each arm; the gate's eval-loss check needs one value per item for both arms.
  2. `evaluate_candidate(...)` -- contamination check of the eval set against the training JSONL, replay scoring of
     both recordings, then the independent promotion gate (incl. the training selection_log.json).

The notebook must only call this after selection_log.json is written (the SplitGuard finalizes selection).
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence

from . import contamination as QC
from . import datasets as D
from . import gates as G
from . import runner as R
from .backends import ReplayBackend

Generate = Callable[[List[Dict[str, str]]], str]
BatchGenerate = Callable[[List[List[Dict[str, str]]]], Sequence[str]]
BatchLoss = Callable[[List[List[Dict[str, str]]]], Sequence[float]]


def _pending_batches(eval_set, done, batch_size):
    """Bounded batches of pending items, preserving frozen item order."""
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    batch = []
    for item in eval_set.items():
        if item.id not in done:
            batch.append(item)
            if len(batch) == batch_size:
                yield batch
                batch = []
    if batch:
        yield batch

DEFAULT_FAMILIES = "vincent.quant.tasks:FAMILIES"


def load_families(spec: str = DEFAULT_FAMILIES) -> Mapping[str, Any]:
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr or "FAMILIES")


def messages_for(item, system: str = "") -> List[Dict[str, str]]:
    return ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": item.prompt}]


def record_replies(generate: Generate, eval_set: D.EvalSet, path: Path, *, system: str = "",
                   count_tokens: Optional[Callable[[str], int]] = None,
                   generate_batch: Optional[BatchGenerate] = None, batch_size: int = 1,
                   progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, Any]:
    """Writes one JSONL row per test item: {"item", "text", "completion_tokens"?}. Resumable: existing rows are kept."""
    path = Path(path)
    done: Dict[str, Dict[str, Any]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[str(r["item"])] = r
    total = sum(1 for _ in eval_set.items()) if progress else 0
    if progress:
        progress(len(done), total)
    with path.open("a", encoding="utf-8") as f:
        for batch in _pending_batches(eval_set, done, batch_size if generate_batch else 1):
            messages = [messages_for(it, system) for it in batch]
            replies = list(generate_batch(messages)) if generate_batch else [generate(messages[0])]
            if len(replies) != len(batch) or any(not isinstance(t, str) for t in replies):
                raise ValueError("invalid batched generation results")
            for it, text in zip(batch, replies):
                row = {"item": it.id, "text": text}
                if count_tokens:
                    row["completion_tokens"] = int(count_tokens(text))
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done[it.id] = row
                if progress and (len(done) % 16 == 0 or len(done) == total):
                    progress(len(done), total)
    return {"path": str(path), "n": len(done), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


LossFn = Callable[[List[Dict[str, str]]], float]


def reference_messages(item, system: str = "") -> List[Dict[str, str]]:
    """The item's prompt (as messages_for builds it) followed by its reference solution as the assistant turn."""
    if not getattr(item, "reference", None):
        raise ValueError(f"{item.id}: no reference solution to compute an eval loss on")
    return messages_for(item, system) + [{"role": "assistant", "content": item.reference}]


def record_losses(loss: LossFn, eval_set: D.EvalSet, path: Path, *, system: str = "",
                  loss_batch: Optional[BatchLoss] = None, batch_size: int = 1,
                  progress: Optional[Callable[[int, int], None]] = None) -> Dict[str, float]:
    """One JSONL row per item: {"item", "loss"} where loss = loss(reference_messages(item)). Resumable."""
    path = Path(path)
    done: Dict[str, float] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[str(r["item"])] = float(r["loss"])
    total = sum(1 for _ in eval_set.items()) if progress else 0
    if progress:
        progress(len(done), total)
    with path.open("a", encoding="utf-8") as f:
        for batch in _pending_batches(eval_set, done, batch_size if loss_batch else 1):
            messages = [reference_messages(it, system) for it in batch]
            values = list(loss_batch(messages)) if loss_batch else [loss(messages[0])]
            if len(values) != len(batch):
                raise ValueError("invalid batched loss result count")
            values = [float(value) for value in values]
            for it, value in zip(batch, values):
                if value != value or value in (float("inf"), float("-inf")):
                    raise ValueError(f"{it.id}: non-finite eval loss")
            for it, value in zip(batch, values):
                f.write(json.dumps({"item": it.id, "loss": value}) + "\n")
                f.flush()
                done[it.id] = value
                if progress and (len(done) % 16 == 0 or len(done) == total):
                    progress(len(done), total)
    return done


def evaluate_candidate(*, eval_set_dir: Path, train_paths: Sequence[Path], selection_log_path: Path,
                       base_replies: Path, candidate_replies: Path, out_dir: Path, model: str, revision: str,
                       families: Any = DEFAULT_FAMILIES, system: str = "",
                       losses_base: Optional[Mapping[str, float]] = None,
                       losses_candidate: Optional[Mapping[str, float]] = None,
                       signing_key: Optional[bytes] = None, config: Optional[G.GateConfig] = None) -> Dict[str, Any]:
    fams = load_families(families) if isinstance(families, str) else families
    es = D.load_eval_set(Path(eval_set_dir))                         # integrity-checked frozen set
    contam = QC.check(es, [Path(p) for p in train_paths])
    out_dir = Path(out_dir)
    runs = {}
    for arm, rec, losses in (("base", base_replies, losses_base), ("candidate", candidate_replies, losses_candidate)):
        be = ReplayBackend.from_jsonl(Path(rec), id=f"{model}:{arm}", model=model, revision=revision)
        try:
            R.run(be, es, out_dir / arm, families=fams, contamination=contam, losses=losses, system=system)
        except QC.ContaminationRefused as e:
            return {"promotable": False, "status": "contaminated", "reason": str(e),
                    "contamination": {k: contam.get(k) for k in ("passed", "flagged_fraction", "report_sha256")}}
        runs[arm] = R.load_run(out_dir / arm)
    sel = json.loads(Path(selection_log_path).read_text(encoding="utf-8"))
    rep = G.evaluate(runs["base"], runs["candidate"], eval_set=es, contamination=contam, selection_log=sel,
                     config=config, signing_key=signing_key)
    (out_dir / "gate_report.json").write_text(json.dumps(rep, indent=1, default=str) + "\n", encoding="utf-8")
    return rep
