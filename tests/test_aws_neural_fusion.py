import json
from pathlib import Path
import pytest

from vincent.neural_fusion.prepare import inventory, validate_plan, allowed_file
from vincent.neural_fusion.weights import fuse_state_dicts

def test_exact_registry_coverage():
    registry = Path(__file__).resolve().parents[1] / "vincent/aws_unified/registry.json"
    models = inventory()
    assert len(models) == 34
    assert {x["id"] for x in models} == {x["id"] for x in json.loads(registry.read_text())}
    assert not any(x["weights_acquired"] for x in models)

def test_require_pinned_reviewed_plan():
    plan = dict(id="openai.gpt-oss-20b", repo="openai/gpt-oss-20b",
                revision="a"*40, license_review="review record", max_bytes=1024)
    assert validate_plan(plan, inventory())["id"] == plan["id"]
    for key, value in [("revision", "main"), ("license_review", ""), ("max_bytes", True),
                       ("id", "unknown"), ("repo", "../bad")]:
        with pytest.raises(ValueError):
            validate_plan(dict(plan, **{key: value}), inventory())

def test_file_policy():
    assert allowed_file("model-00001-of-00002.safetensors")
    assert allowed_file("config.json")
    for name in ["../x.json", "/x.json", "model.bin", "remote.py", "model.pkl"]:
        assert not allowed_file(name)

def test_real_tensor_fusion_and_rejections():
    torch = pytest.importorskip("torch")
    a, b = {"w": torch.tensor([1., 3.])}, {"w": torch.tensor([5., 7.])}
    assert torch.equal(fuse_state_dicts([a,b], [1,3], verified_lineage=True)["w"],
                       torch.tensor([4.,6.]))
    with pytest.raises(ValueError):
        fuse_state_dicts([a,b], [1,3])
    with pytest.raises(ValueError):
        fuse_state_dicts([a,b], [1,0], verified_lineage=True)
    with pytest.raises(ValueError):
        fuse_state_dicts([a,{"w": torch.tensor([1.])}], [1,1], verified_lineage=True)
    with pytest.raises(ValueError):
        fuse_state_dicts([{"i": torch.tensor([1])},{"i": torch.tensor([2])}],
                         [1,1], verified_lineage=True)
