import json

import pytest
import torch
from torch import nn

from vincent.learning_control import campaign as CP
from vincent.learning_control import custody_check as CC

CID = "native-progressive-a10g-v1"


class Tiny(nn.Module):
    vocab_size = 50

    def __init__(self, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.emb = nn.Embedding(50, 8)
        self.head = nn.Linear(8, 50)

    def forward(self, x):
        return {"logits": self.head(self.emb(x))}


def authorize(root):
    root.mkdir()
    (root / CP.MARKER).write_text(json.dumps({"campaign_id": CID, "scope": "candidates", "parent_writes": False}))
    return root


def test_no_marker_no_write(tmp_path):
    (tmp_path / "r").mkdir()
    with pytest.raises(PermissionError):
        CC.write_probe(Tiny(), tmp_path / "r", CID)
    assert not (tmp_path / "r" / CC.PROBE_ARM).exists()


def test_write_then_restore_on_fresh_model(tmp_path):
    root = authorize(tmp_path / "r")
    marker = (root / CP.MARKER).read_bytes()
    w = CC.write_probe(Tiny(), root, CID)
    assert w["saved"] == 1 and w["readback_equal"] == 1 and w["overwrite_refused"] == 1 and w["file_matches_manifest"] == 1 and w["marker_unchanged"] == 1
    r = CC.restore_probe(Tiny(), root, CID)
    assert r["restored"] == 1 and r["params_exact"] == 1 and r["parent_start_verified"] == 1 and r["argmax_equal"] == 1
    assert r["params"] == w["params"] and r["file"] == w["file"] and r["marker"] == w["marker"]
    assert (root / CP.MARKER).read_bytes() == marker
    with pytest.raises(FileExistsError):
        CC.write_probe(Tiny(), root, CID)


def test_corruption_and_wrong_start_are_detected(tmp_path):
    root = authorize(tmp_path / "r")
    CC.write_probe(Tiny(), root, CID)
    with pytest.raises(ValueError, match="parent"):
        CC.restore_probe(Tiny(seed=1), root, CID)
    f = CC.probe_dir(root) / "trainable.safetensors"
    b = bytearray(f.read_bytes())
    b[-1] ^= 1
    f.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="integrity"):
        CC.restore_probe(Tiny(), root, CID)


def test_report_values_are_numbers(tmp_path):
    root = authorize(tmp_path / "r")
    w = CC.write_probe(Tiny(), root, CID)
    flat = [v for x in w.values() for v in (x.values() if isinstance(x, dict) else [x])]
    assert all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in flat)
    assert all(v < 2 ** 53 for v in flat)


def test_probe_arm_cannot_collide_with_campaign_arms():
    assert CC.PROBE_ARM not in CP.ARMS
    assert "trace" not in CC.PROBE_ARM and "token" not in CC.PROBE_ARM


def test_child_fails_closed_in_public_ci(tmp_path, monkeypatch):
    monkeypatch.setenv("VINCENT_CPU_PROFILE", "github-public")
    CC.child_main([str(tmp_path), "1e18", "write"])
    r = json.loads((tmp_path / "receipt.json").read_text())
    assert r["status"] == "HOLD" and r["stage"] == "ADMISSION" and r["error_type"] == "ValueError" and r["parent_unchanged"] is None and r["actual_model"] == 0
    CC.child_main([str(tmp_path), "1e18", "bogus"])
    assert json.loads((tmp_path / "receipt.json").read_text())["status"] == "HOLD"


def test_flatten_is_shallow_numbers():
    assert CC.flatten({"a": True, "file": {"hi": 1, "lo": 2}}) == {"a": 1, "file_hi": 1, "file_lo": 2}
