"""Adversarial security, corruption, and exact-resume tests for vincent/training/staged_qlora.py Checkpointer."""
import hashlib
import json
import os
import pickle
import random
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from safetensors.torch import save as st_save

from vincent.training import staged_qlora as SQ

ROOT = Path(__file__).resolve().parent.parent


class _PickleRCE:
    """Malicious pickle gadget that writes a marker file if unpickled."""

    def __init__(self, marker: Path):
        self.marker = str(marker)

    def __reduce__(self):
        return (Path.write_text, (Path(self.marker), "PWNED"))


class _TinyNet(nn.Module):
    """Tiny network with one frozen base layer and trainable adapter-like layers + dropout."""

    def __init__(self, seed: int = 0):
        super().__init__()
        torch.manual_seed(seed)
        self.frozen_base = nn.Linear(6, 6, bias=False)
        for p in self.frozen_base.parameters():
            p.requires_grad_(False)
        self.drop = nn.Dropout(0.25)
        self.head = nn.Linear(6, 4)

    def forward(self, x):
        return self.head(self.drop(self.frozen_base(x)))


def _write_forged_ckpt(stage_dir: Path, filename: str, tensors: dict, meta: dict, *,
                       manifest_overrides: dict | None = None, stage: str = "sft", step: int = 1) -> Path:
    stage_dir.mkdir(parents=True, exist_ok=True)
    meta_json = json.dumps(meta, sort_keys=True, separators=(",", ":"))
    data = st_save(tensors, metadata={"vincent_checkpoint": meta_json})
    path = stage_dir / filename
    path.write_bytes(data)
    manifest = {
        "format": SQ.CHECKPOINT_FORMAT,
        "filename": filename,
        "stage": stage,
        "step": step,
        "size": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "config_hash": meta.get("config_hash"),
    }
    if manifest_overrides:
        manifest.update(manifest_overrides)
    SQ._manifest_path(path).write_text(json.dumps(manifest, sort_keys=True, indent=2), encoding="utf-8")
    return path


def _valid_meta(model: nn.Module, *, stage: str = "sft", step: int = 1, config_hash=None) -> tuple[dict, dict]:
    trainable = SQ._trainable_state(model)
    tensors = {f"param::{k}": v for k, v in trainable.items()}
    tensors["rng::torch_cpu"] = torch.get_rng_state().detach().cpu().contiguous().clone()
    meta = {
        "format": SQ.CHECKPOINT_FORMAT,
        "stage": stage,
        "step": step,
        "config_hash": config_hash,
        "trainable_keys": list(trainable.keys()),
        "optim": None,
        "py_rng": SQ._encode_py_rng(random.getstate()),
        "torch_rng": "rng::torch_cpu",
        "cuda_rng": [],
        "extra": {},
    }
    return tensors, meta


# ------------------------------------------------------------------ 1. Zero-pickle / malicious payloads
def test_staged_qlora_has_zero_pickle_or_torch_load_calls():
    src = (ROOT / "vincent" / "training" / "staged_qlora.py").read_text(encoding="utf-8")
    assert "torch.load(" not in src
    assert "torch.save(" not in src
    assert "import pickle" not in src


def test_malicious_pickle_pt_checkpoint_is_refused_and_never_executed(tmp_path):
    m = _TinyNet(0)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    ck = SQ.Checkpointer(tmp_path, keep_last=3)
    ck.save("sft", 1, m, opt)
    marker = tmp_path / "rce_triggered.txt"
    evil_pt = tmp_path / "sft" / "step_00000009.pt"
    evil_bytes = pickle.dumps(_PickleRCE(marker))
    evil_pt.write_bytes(evil_bytes)
    evil_pt.with_suffix(".sha256").write_text(hashlib.sha256(evil_bytes).hexdigest(), encoding="utf-8")
    with pytest.raises(SQ.CheckpointSecurityError, match="pickle"):
        ck.latest("sft")
    with pytest.raises(SQ.CheckpointSecurityError, match="pickle"):
        ck.restore("sft", _TinyNet(1), None)
    with pytest.raises(SQ.CheckpointSecurityError, match="pickle"):
        ck.load_file(evil_pt, expected_stage="sft")
    assert not marker.exists()


def test_pickle_disguised_as_safetensors_with_forged_manifest_rejected(tmp_path):
    marker = tmp_path / "rce_disguised.txt"
    evil_bytes = pickle.dumps(_PickleRCE(marker))
    stage_dir = tmp_path / "sft"
    stage_dir.mkdir(parents=True)
    path = stage_dir / "step_00000005.safetensors"
    path.write_bytes(evil_bytes)
    manifest = {
        "format": SQ.CHECKPOINT_FORMAT,
        "filename": path.name,
        "stage": "sft",
        "step": 5,
        "size": len(evil_bytes),
        "sha256": hashlib.sha256(evil_bytes).hexdigest(),
        "config_hash": None,
    }
    SQ._manifest_path(path).write_text(json.dumps(manifest), encoding="utf-8")
    ck = SQ.Checkpointer(tmp_path)
    with pytest.raises(SQ.CheckpointSecurityError):
        ck.latest("sft")
    with pytest.raises(SQ.CheckpointSecurityError):
        ck.load_file(path, expected_stage="sft")
    assert not marker.exists()


def test_symlink_escape_and_stage_path_traversal_refused(tmp_path):
    ck = SQ.Checkpointer(tmp_path / "ck")
    m = _TinyNet(0)
    for bad_stage in ("", ".", "..", "../escape", "sft/nested", "a\\b"):
        with pytest.raises(SQ.CheckpointSecurityError):
            ck.save(bad_stage, 1, m, None)
        with pytest.raises(SQ.CheckpointSecurityError):
            ck.latest(bad_stage)
    ck.save("sft", 1, m, None)
    outside = tmp_path / "secret.txt"
    outside.write_text("top-secret", encoding="utf-8")
    os.symlink(outside, tmp_path / "ck" / "sft" / "step_00000009.safetensors")
    with pytest.raises(SQ.CheckpointSecurityError, match="symlink"):
        ck.latest("sft")
    (tmp_path / "ck" / "sft" / "step_00000009.safetensors").unlink()
    os.symlink(outside, tmp_path / "ck" / "sft" / "DONE")
    with pytest.raises(SQ.CheckpointSecurityError, match="symlink"):
        ck.done("sft")


# ------------------------------------------------------------------ 2. Corruption & HMAC integrity
def test_corruption_truncation_bitflip_and_missing_manifest_fall_back(tmp_path):
    m = _TinyNet(0)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    ck = SQ.Checkpointer(tmp_path, keep_last=4)
    p1 = ck.save("sft", 1, m, opt)
    p2 = ck.save("sft", 2, m, opt)
    raw2 = p2.read_bytes()

    # Single bit-flip inside payload (same file size): load_file raises corruption, latest falls back to step 1.
    flipped = bytearray(raw2)
    flipped[-1] ^= 0x01
    p2.write_bytes(bytes(flipped))
    with pytest.raises(SQ.CheckpointCorruptionError):
        ck.load_file(p2, expected_stage="sft")
    assert ck.latest("sft")["step"] == 1

    # Missing manifest (crash between file replace and manifest write): falls back to step 1.
    p2.write_bytes(raw2)
    SQ._manifest_path(p2).unlink()
    with pytest.raises(SQ.CheckpointCorruptionError):
        ck.load_file(p2, expected_stage="sft")
    assert ck.latest("sft")["step"] == 1

    # Corrupt step 1 as well: latest returns None, require_exists raises CheckpointCorruptionError.
    p1.write_bytes(p1.read_bytes()[:-5])
    assert ck.latest("sft") is None
    with pytest.raises(SQ.CheckpointCorruptionError):
        ck.restore("sft", _TinyNet(1), None, require_exists=True)


def test_hmac_blocks_tampering_even_when_attacker_rewrites_sha256(tmp_path):
    key = b"unit-test-hmac-secret-key-012345"
    m = _TinyNet(0)
    ck = SQ.Checkpointer(tmp_path, keep_last=3, hmac_key=key)
    ck.save("sft", 1, m, None)
    p2 = ck.save("sft", 2, m, None)
    # Attacker tampers with p2 and recomputes sha256 + size in the manifest without the HMAC key.
    raw = bytearray(p2.read_bytes())
    raw[-1] ^= 0xFF
    p2.write_bytes(bytes(raw))
    mpath = SQ._manifest_path(p2)
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    manifest["sha256"] = hashlib.sha256(bytes(raw)).hexdigest()
    manifest["size"] = len(raw)
    mpath.write_text(json.dumps(manifest), encoding="utf-8")
    # Fails closed (does NOT silently roll back past an HMAC forgery).
    with pytest.raises(SQ.CheckpointSecurityError, match="HMAC"):
        ck.latest("sft")

    # Tampering with DONE marker (inflating eval acc) is also refused.
    ck.mark_done("sft", {"eval": {"acc": 0.42}})
    done_path = tmp_path / "sft" / "DONE"
    doc = json.loads(done_path.read_text(encoding="utf-8"))
    doc["summary"]["eval"]["acc"] = 0.99
    done_path.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(SQ.CheckpointSecurityError):
        ck.done("sft")


# ------------------------------------------------------------------ 3. Schema / state-poisoning attacks
def test_forged_cross_stage_step_mismatch_and_extra_tensors_rejected(tmp_path):
    m = _TinyNet(0)
    ck = SQ.Checkpointer(tmp_path)
    # Cross-stage substitution: sft checkpoint copied into rft directory.
    ck.save("sft", 1, m, None)
    rft_dir = tmp_path / "rft"
    rft_dir.mkdir()
    (rft_dir / "step_00000001.safetensors").write_bytes((tmp_path / "sft" / "step_00000001.safetensors").read_bytes())
    (rft_dir / "step_00000001.manifest.json").write_bytes((tmp_path / "sft" / "step_00000001.manifest.json").read_bytes())
    with pytest.raises(SQ.CheckpointSecurityError, match="stage mismatch"):
        ck.latest("rft")

    # Step mismatch between filename and manifest/metadata.
    tensors, meta = _valid_meta(m, stage="grpo", step=1)
    _write_forged_ckpt(tmp_path / "grpo", "step_00000009.safetensors", tensors, meta, stage="grpo", step=1)
    with pytest.raises(SQ.CheckpointSecurityError, match="step mismatch"):
        ck.latest("grpo")

    # Hidden unreferenced tensor smuggled inside safetensors.
    tensors2, meta2 = _valid_meta(m, stage="extra_stage", step=1)
    tensors2["smuggled::payload"] = torch.zeros(4)
    _write_forged_ckpt(tmp_path / "extra_stage", "step_00000001.safetensors", tensors2, meta2, stage="extra_stage", step=1)
    with pytest.raises(SQ.CheckpointSecurityError, match="unreferenced"):
        ck.latest("extra_stage")


def test_poisoned_rng_and_frozen_weight_overwrite_refused_atomically(tmp_path):
    m = _TinyNet(0)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2)
    ck = SQ.Checkpointer(tmp_path)

    # 1) Poisoned Python RNG (MT19937 index out of range -> 999999).
    tensors, meta = _valid_meta(m, stage="bad_pyrng", step=1)
    meta["py_rng"]["state"][624] = 999999
    _write_forged_ckpt(tmp_path / "bad_pyrng", "step_00000001.safetensors", tensors, meta, stage="bad_pyrng", step=1)
    with pytest.raises(SQ.CheckpointSecurityError, match="Python RNG"):
        ck.latest("bad_pyrng")

    # 2) Poisoned PyTorch RNG (wrong dtype / length).
    tensors2, meta2 = _valid_meta(m, stage="bad_trng", step=1)
    tensors2["rng::torch_cpu"] = torch.zeros(16, dtype=torch.float32)
    _write_forged_ckpt(tmp_path / "bad_trng", "step_00000001.safetensors", tensors2, meta2, stage="bad_trng", step=1)
    with pytest.raises(SQ.CheckpointSecurityError, match="torch_rng"):
        ck.latest("bad_trng")

    # 3) Attempt to overwrite frozen base parameter: must fail AND leave target weights/RNG untouched.
    tensors3, meta3 = _valid_meta(m, stage="frozen_attack", step=1)
    tensors3["param::frozen_base.weight"] = torch.full_like(m.frozen_base.weight, 999.0)
    meta3["trainable_keys"].append("frozen_base.weight")
    _write_forged_ckpt(tmp_path / "frozen_attack", "step_00000001.safetensors", tensors3, meta3, stage="frozen_attack", step=1)
    target = _TinyNet(7)
    before_weights = {k: v.clone() for k, v in target.state_dict().items()}
    random.seed(123)
    torch.manual_seed(456)
    py_before = random.getstate()
    th_before = torch.get_rng_state().clone()
    with pytest.raises(SQ.CheckpointSecurityError, match="parameter mismatch"):
        ck.restore("frozen_attack", target, opt)
    assert all(torch.equal(before_weights[k], v) for k, v in target.state_dict().items())
    assert random.getstate() == py_before and torch.equal(torch.get_rng_state(), th_before)

    # 4) Bad optimizer tensor shape: must fail BEFORE mutating model weights.
    tensors4, meta4 = _valid_meta(m, stage="bad_opt", step=1)
    tensors4["opt::0::exp_avg"] = torch.zeros((99, 99))
    meta4["optim"] = {
        "param_groups": [{"lr": 1e-2, "betas": {"__tuple__": [0.9, 0.95]}, "eps": 1e-8, "weight_decay": 0.0,
                          "amsgrad": False, "maximize": False, "foreach": None, "capturable": False,
                          "differentiable": False, "fused": None, "params": [0, 1]}],
        "state": {"0": {"exp_avg": {"__tensor__": "opt::0::exp_avg"}}},
    }
    _write_forged_ckpt(tmp_path / "bad_opt", "step_00000001.safetensors", tensors4, meta4, stage="bad_opt", step=1)
    target2 = _TinyNet(9)
    opt2 = torch.optim.AdamW([p for p in target2.parameters() if p.requires_grad], lr=1e-2)
    before2 = {k: v.clone() for k, v in target2.state_dict().items()}
    with pytest.raises(SQ.CheckpointSecurityError, match="shape mismatch"):
        ck.restore("bad_opt", target2, opt2)
    assert all(torch.equal(before2[k], v) for k, v in target2.state_dict().items())


# ------------------------------------------------------------------ 4. Exact resume correctness
def test_secure_checkpoint_optimizer_and_rng_resume_is_bitwise_exact(tmp_path):
    def _run_steps(model, opt, start, end):
        model.train()
        for step in range(start, end):
            x = torch.randn(4, 6)
            y = torch.tensor([random.randrange(4) for _ in range(4)])
            loss = nn.functional.cross_entropy(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

    # Uninterrupted 6-step run.
    random.seed(42)
    torch.manual_seed(42)
    m_full = _TinyNet(0)
    opt_full = torch.optim.AdamW([p for p in m_full.parameters() if p.requires_grad], lr=5e-3, betas=(0.9, 0.95))
    _run_steps(m_full, opt_full, 0, 6)
    next_py_full = random.random()
    next_th_full = torch.rand(5)

    # Interrupted at step 3, saved with HMAC-authenticated Checkpointer, then resumed with scrambled RNGs.
    random.seed(42)
    torch.manual_seed(42)
    m_part = _TinyNet(0)
    opt_part = torch.optim.AdamW([p for p in m_part.parameters() if p.requires_grad], lr=5e-3, betas=(0.9, 0.95))
    _run_steps(m_part, opt_part, 0, 3)
    ck = SQ.Checkpointer(tmp_path, config_hash="cfg-exact-resume", hmac_key=b"exact-resume-hmac-key-0123")
    gen = torch.Generator().manual_seed(99)
    _ = torch.rand(3, generator=gen)
    expected_gen_next = torch.rand(3, generator=torch.Generator().set_state(gen.get_state()))
    saved = ck.save("sft", 3, m_part, opt_part, {"gen": gen.get_state(), "rates": [0.25, 0.75]})
    assert saved.suffix == ".safetensors"

    # Fresh model/optimizer + completely different global RNG states.
    random.seed(9999)
    torch.manual_seed(8888)
    m_res = _TinyNet(0)
    opt_res = torch.optim.AdamW([p for p in m_res.parameters() if p.requires_grad], lr=5e-3, betas=(0.9, 0.95))
    assert ck.restore("sft", m_res, opt_res) == 3
    loaded = ck.latest("sft")
    gen_res = torch.Generator()
    gen_res.set_state(loaded["extra"]["gen"])
    assert torch.equal(torch.rand(3, generator=gen_res), expected_gen_next)
    assert loaded["extra"]["rates"] == [0.25, 0.75]

    _run_steps(m_res, opt_res, 3, 6)
    assert random.random() == next_py_full
    assert torch.equal(torch.rand(5), next_th_full)
    for k, v in m_full.state_dict().items():
        assert torch.equal(v, m_res.state_dict()[k]), f"weight mismatch for {k}"
    sf, sr = opt_full.state_dict()["state"], opt_res.state_dict()["state"]
    assert set(sf.keys()) == set(sr.keys())
    for pid in sf:
        for sk in sf[pid]:
            assert torch.equal(sf[pid][sk], sr[pid][sk]), f"optim mismatch for {pid}.{sk}"
