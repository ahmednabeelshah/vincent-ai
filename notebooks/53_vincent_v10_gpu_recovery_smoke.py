# Databricks notebook source
"""One-shot A10G infrastructure smoke. No persistent write or quality claim."""
import gc
import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

# Set before CUDA context creation. No approximate parity is accepted.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
root = next((p for p in (Path.cwd(), *Path.cwd().parents)
             if (p / "vincent/neural_fusion/v10_joint.py").is_file()), None)
if root is None:
    raise RuntimeError("Pinned source not found")
sys.path.insert(0, str(root))
import torch
from vincent.neural_fusion.expanded_fusion import restore_expanded_checkpoint
from vincent.neural_fusion.paired_checkpoint_eval import verified_checkpoint, V7_MANIFEST
from vincent.neural_fusion.v10_curriculum import training_curriculum
from vincent.neural_fusion.v10_joint import encode_curriculum_row, train_v10_joint
from vincent.neural_fusion.v10_resume import Store, MAX_STATE_BYTES

V9B = "bea9feceb327c662184baaba43d5f9a54a148ea5da7951c404e0c08c4479f661"
VOLUME = Path("/Volumes/workspace/default/vincent_checkpoints")
PARENT = VOLUME / "native_sampled_recovery_v9b"
TEACHER = VOLUME / "native_sampled_all_peer_expansion_v7"


def fingerprint(model):
    h = hashlib.sha256()
    for name, p in sorted(model.named_parameters()):
        if not p.requires_grad:
            continue
        t = p.detach().cpu().contiguous()
        h.update(json.dumps([name, str(t.dtype), list(t.shape)], separators=(",", ":")).encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def restore(path):
    model, tok, _ = restore_expanded_checkpoint(path)
    if len(model.peer_ids) != 27 or model.config["source_backbone"] is not None:
        raise ValueError("Unexpected model architecture")
    return model, tok


class PauseAfterOne:
    calls = 0
    def remaining(self):
        self.calls += 1
        return 1000 if self.calls == 1 else 0


def main():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or "A10G" not in torch.cuda.get_device_name(0):
        raise RuntimeError("One A10G required")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats()
    verified_checkpoint(PARENT, V9B)
    verified_checkpoint(TEACHER, V7_MANIFEST)
    teacher, teacher_tok = restore(TEACHER)
    model, tok = restore(PARENT)
    if tok.sha256() != teacher_tok.sha256():
        raise ValueError("Tokenizer mismatch")
    rows, _ = training_curriculum(n=64)
    encoded = []
    for r in rows[:4]:
        ids, labels, tags = encode_curriculum_row(tok, r, model.max_seq_len)
        encoded.append(dict(input_ids=ids, labels=labels, tags=tags, op=r["op"]))
    replay = [dict(input_ids=r["input_ids"], labels=r["labels"]) for r in encoded[:2]]
    curriculum = encoded[2:]
    kwargs = dict(steps=2, replay_per_step=1, curriculum_per_step=1)
    teacher = teacher.cuda().eval()
    model = model.cuda()
    torch.manual_seed(901); torch.cuda.manual_seed_all(901)
    full = train_v10_joint(model, teacher, tok, replay, curriculum, **kwargs)
    uninterrupted = fingerprint(model)
    del model
    gc.collect(); torch.cuda.empty_cache()
    # All synthetic-state snapshots are private to driver-local /tmp and deleted
    # by the temporary directory context. Never open a persistent write path.
    with tempfile.TemporaryDirectory(prefix="vincent-v10-gpu-smoke-", dir="/tmp") as tmp:
        store = Store(Path(tmp) / "state", {"fixture":"gpu-infra-smoke","parent":V9B})
        model, _ = restore(PARENT)
        model = model.cuda()
        torch.manual_seed(901); torch.cuda.manual_seed_all(901)
        paused = train_v10_joint(model, teacher, tok, replay, curriculum,
                                 resume_store=store, budget=PauseAfterOne(), checkpoint_every=1, **kwargs)
        if paused["complete"] or paused["steps"] != 1:
            raise ValueError("Pause checkpoint not reached")
        first = store.latest_step()
        if first is None or first["next_step"] != 1:
            raise ValueError("Local snapshot readback failed")
        del first, model
        gc.collect(); torch.cuda.empty_cache()
        model, _ = restore(PARENT)
        model = model.cuda()
        result = train_v10_joint(model, teacher, tok, replay, curriculum,
                                 resume_store=store, checkpoint_every=1, **kwargs)
        resumed = fingerprint(model)
        snapshot_bytes = [p.stat().st_size for p in sorted(store.root.glob("step-*/payload"))]
        if len(snapshot_bytes) != 2 or any(not 0 < n <= MAX_STATE_BYTES for n in snapshot_bytes):
            raise ValueError("Unexpected checkpoint bytes")
        parity = (result["complete"] is True and result["steps"] == 2 and
                  uninterrupted == resumed and full["last_window"] == result["last_window"])
    verified_checkpoint(PARENT, V9B)
    verified_checkpoint(TEACHER, V7_MANIFEST)
    return dict(status="V10_GPU_RECOVERY_SMOKE_COMPLETED", gpu=torch.cuda.get_device_name(0),
                parent_manifest=V9B, peers=27, resumed_steps=2, total_optimizer_steps=4,
                exact_resume_parity=parity, snapshot_bytes=snapshot_bytes,
                peak_reserved_bytes=torch.cuda.max_memory_reserved(), persistent_writes=False,
                remote_quota_verified=False, quality_acceptance=False, promotion_allowed=False,
                effective_runner_sha256=hashlib.sha256(spark.sql("SELECT current_user() AS runner").first()["runner"].encode()).hexdigest())


dbutils.notebook.exit(json.dumps(main(), allow_nan=False))
