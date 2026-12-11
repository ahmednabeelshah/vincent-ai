"""CPU-only recovery audit contract tests; no Databricks or GPU."""
import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "resume_audit", Path(__file__).resolve().parents[1] / "scripts/audit_vincent_v8_resume.py"
)
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)
H = "a" * 64
D = "b" * 64

def write_json(path, obj):
    path.write_text(json.dumps(obj), encoding="utf-8")

def make_ckpt(store, step, lr=None):
    ident = f"ckpt-{step:08d}-123456789abc"
    d = store / ident
    d.mkdir(parents=True)
    (d / "adapter.safetensors").write_bytes(b"synthetic fixture, not a real tensor")
    state = {"step": step}
    opt = None
    if lr is not None:
        state.update(lr=lr, config_hash=H, rng={"test": 1},
                     candidate={"next_step": step, "losses": [1.0]*step,
                                "lrs": [lr]*step, "stopper": {"best": 1.0},
                                "expect": {"test": 1}})
        (d / "optimizer.safetensors").write_bytes(b"synthetic optimizer")
        write_json(d / "optimizer_groups.json", {"groups": []})
        opt = {"shards": ["optimizer.safetensors"]}
    write_json(d / "trainer_state.json", state)
    files = {}
    for p in d.iterdir():
        raw = p.read_bytes()
        files[p.name] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    m = {"format": "vincent-quant-adapter-v1", "id": ident, "step": step,
         "config_hash": H, "dataset_sha256": D, "files": files,
         "adapter": {"shards": ["adapter.safetensors"]}, "optimizer": opt}
    write_json(d / "manifest.json", m)
    sha = hashlib.sha256((d / "manifest.json").read_bytes()).hexdigest()
    (d / "COMMITTED").write_text(sha)
    return ident, sha, d

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        ck = self.root / "checkpoints"
        init, sha, _ = make_ckpt(ck / "init", 0)
        c1, _, _ = make_ckpt(ck / "lr_1e-05", 50)
        c2, _, _ = make_ckpt(ck / "lr_2e-05", 100)
        _, _, self.candidate = make_ckpt(ck / "lr_5e-05", 250, 5e-5)
        self.grid = {"schema": "vincent.quant.v7.grid/1", "config_hash": H,
                     "train_sha256": D, "validation_sha256": "c"*64,
                     "lr_grid": [1e-5, 2e-5, 5e-5], "stress": {"passed": True},
                     "init": {"id": init, "manifest_sha256": sha},
                     "completed": {
                         "1e-05": {"lr": 1e-5, "best_validation_loss": 0.9,
                                    "best_store": "lr_1e-05", "best_ref": c1, "best_step": 50},
                         "2e-05": {"lr": 2e-5, "best_validation_loss": 0.8,
                                    "best_store": "lr_2e-05", "best_ref": c2, "best_step": 100}}}
        write_json(self.root / "grid_state.json", self.grid)
    def test_valid_fixture(self):
        r = audit.audit(self.root)
        self.assertEqual(r["resume"]["step"], 250)
        self.assertTrue(r["resume"]["optimizer_verified"])
        self.assertFalse(r["gpu_authorized"])
    def test_tampered_optimizer_refused(self):
        (self.candidate / "optimizer.safetensors").write_bytes(b"bad")
        with self.assertRaises(ValueError):
            audit.audit(self.root)
    def test_no_fallback_when_newest_corrupted(self):
        make_ckpt(self.root / "checkpoints/lr_5e-05", 200, 5e-5)
        (self.candidate / "COMMITTED").write_text("bad")
        with self.assertRaises(ValueError):
            audit.audit(self.root)
    def test_incomplete_grid_refused(self):
        self.grid["completed"].pop("2e-05")
        write_json(self.root / "grid_state.json", self.grid)
        with self.assertRaises(ValueError):
            audit.audit(self.root)
    def test_missing_volume_refused(self):
        with self.assertRaises(ValueError):
            audit.audit(self.root / "missing")
    def test_earlier_step_refused(self):
        import shutil
        shutil.rmtree(self.candidate)
        make_ckpt(self.root / "checkpoints/lr_5e-05", 249, 5e-5)
        with self.assertRaises(ValueError):
            audit.audit(self.root)

if __name__ == "__main__":
    unittest.main()
