"""Bridge reviewed, offline research inputs to the V11 execution runtime."""

import hashlib
import json
from pathlib import Path
import re

from .expanded_fusion import restore_expanded_checkpoint
from .paired_checkpoint_eval import verified_checkpoint
from .v10_resume import file_sha
from .v11_distillation import (
    SparseStepDistribution, TeacherArtifact, TeacherSample, TeacherSpec,
    validate_teacher_artifact,
)
from .vincent_native.architecture import load_vincent_checkpoint


def read_pinned_json(path, sha256, *, max_bytes):
    path = Path(path)
    if not re.fullmatch(r"[a-f0-9]{64}", sha256) or path.is_symlink() or not path.is_file():
        raise ValueError("Invalid pinned input")
    if not 0 < path.stat().st_size <= max_bytes:
        raise ValueError("Pinned input exceeds byte cap")
    with path.open("rb") as f:
        raw = f.read(max_bytes + 1)
    if not 0 < len(raw) <= max_bytes:
        raise ValueError("Pinned input exceeds byte cap")
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("Pinned input checksum mismatch")
    return json.loads(raw)


def load_private_parent(path, manifest_sha256):
    """Load the existing private format, including sampled V9B/V10 peer banks."""
    path = Path(path)
    if path.is_symlink() or not re.fullmatch(r"[a-f0-9]{64}", manifest_sha256):
        raise ValueError("Invalid private checkpoint identity")
    for name in ("VINCent_COMPLETE.json", "provenance_manifest.json"):
        member = path / name
        if member.is_symlink() or not member.is_file() or not 0 < member.stat().st_size <= 2 * 1024**2:
            raise ValueError("Invalid private checkpoint metadata")
    manifest = verified_checkpoint(path, manifest_sha256)
    cfg = read_pinned_json(path / "config.json", manifest["config_sha256"], max_bytes=2 * 1024**2)
    load = restore_expanded_checkpoint if "peer_expansion" in cfg else load_vincent_checkpoint
    model, tokenizer, restored = load(path)
    if restored != manifest or file_sha(path / "provenance_manifest.json") != manifest_sha256:
        raise ValueError("Checkpoint identity changed during load")
    return model, tokenizer, manifest


def load_teacher_artifact(path, sha256, config):
    """The execution plan pins the whole JSON, including token maps and labels."""
    raw = read_pinned_json(path, sha256, max_bytes=config.max_artifact_bytes)
    if raw["schema"] != "vincent-v11-offline-teacher-v1":
        raise ValueError("Invalid teacher bundle schema")
    spec = dict(raw["spec"])
    spec["id_to_token"] = {int(k): v for k, v in spec["id_to_token"].items()}
    if spec.get("id_to_bytes") is not None:
        spec["id_to_bytes"] = {int(k): bytes.fromhex(v) for k, v in spec["id_to_bytes"].items()}

    def sample(doc):
        return TeacherSample(**{
            **doc,
            "teacher_byte_spans": tuple(tuple(span) for span in doc["teacher_byte_spans"]),
            "step_distributions": tuple(SparseStepDistribution(tuple(d["token_ids"]), tuple(d["probs"]))
                                        for d in doc["step_distributions"]),
        })

    artifact = TeacherArtifact(TeacherSpec(**spec), tuple(sample(row) for row in raw["samples"]),
                               raw["artifact_sha256"])
    validate_teacher_artifact(artifact, max_artifact_bytes=config.max_artifact_bytes,
                              max_samples=config.max_samples_per_teacher, max_top_k=config.max_top_k_per_step)
    return artifact
