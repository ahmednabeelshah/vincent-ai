import hashlib
from pathlib import Path

import pytest
import torch

from vincent.neural_fusion.compiled_artifact_store import (
    ArtifactIntegrityError, CompiledArtifactStore, generate_key,
)


def test_key_hashes_tensor_contents_not_only_shape_or_dtype():
    a = {"weight": torch.tensor([[1.0, 2.0], [3.0, 4.0]])}
    b = {"weight": torch.tensor([[1.0, 2.0], [3.0, 5.0]])}
    assert a["weight"].shape == b["weight"].shape
    assert a["weight"].dtype == b["weight"].dtype
    assert generate_key(a) != generate_key(b)


def test_key_includes_tensor_name_dtype_shape_and_build_metadata():
    value = {"folded": torch.arange(6, dtype=torch.float32).reshape(2, 3)}
    assert generate_key(value) == generate_key(value)
    assert generate_key(value) != generate_key({"other": value["folded"]})
    assert generate_key(value) != generate_key({"folded": value["folded"].to(torch.float64)})
    assert generate_key(value) != generate_key(value, {"compute_dtype": "bf16"})


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.int8, torch.bfloat16])
def test_atomic_store_round_trip_preserves_tensor_values_and_metadata(tmp_path, dtype):
    store = CompiledArtifactStore(tmp_path / "cache")
    tensors = {"gate": torch.arange(12).reshape(3, 4).to(dtype), "biasless": torch.ones(2, dtype=dtype)}
    metadata = {"kind": "swiglu", "format": "bridge-fold-v1"}
    key = generate_key(tensors, metadata)
    assert store.get(key) is None
    assert store.put(key, tensors, metadata) is True
    loaded = store.get(key)
    assert set(loaded) == set(tensors)
    for name in tensors:
        assert torch.equal(loaded[name], tensors[name].cpu())
        assert loaded[name].dtype == tensors[name].dtype
    assert list((tmp_path / "cache").glob("*.tmp")) == []
    assert len(list((tmp_path / "cache").glob("*.vca"))) == 1


def test_store_rejects_wrong_key_and_tampered_payload(tmp_path):
    store = CompiledArtifactStore(tmp_path / "cache")
    tensors = {"matrix": torch.arange(9, dtype=torch.float32).reshape(3, 3)}
    key = generate_key(tensors)
    with pytest.raises(ValueError):
        store.put("0" * 64, tensors)
    store.put(key, tensors)
    path = Path(tmp_path / "cache" / (key + ".vca"))
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0x01
    path.write_bytes(raw)
    with pytest.raises(ArtifactIntegrityError, match="checksum"):
        store.get(key)


def test_store_rejects_corrupt_header_and_does_not_treat_it_as_a_miss(tmp_path):
    store = CompiledArtifactStore(tmp_path / "cache")
    key = generate_key({"x": torch.ones(2)})
    path = Path(tmp_path / "cache" / (key + ".vca"))
    path.write_bytes(b"not-a-cache")
    with pytest.raises(ArtifactIntegrityError):
        store.get(key)


def test_cache_payload_is_integrity_checked_but_key_tracks_source_inputs(tmp_path):
    store = CompiledArtifactStore(tmp_path / "cache")
    source = {"bridge": torch.tensor([[2.0, 3.0]])}
    compiled = {"folded": torch.tensor([[6.0, 9.0]])}
    metadata = {"kind": "matrix_proj"}
    key = generate_key(source, metadata)
    store.put(key, compiled, metadata, key_tensors=source)
    loaded = store.get(key, key_tensors=source, metadata=metadata)
    assert torch.equal(loaded["folded"], compiled["folded"])
    changed_source = {"bridge": torch.tensor([[2.0, 4.0]])}
    with pytest.raises(ValueError, match="source tensor contents"):
        store.get(key, key_tensors=changed_source, metadata=metadata)
    with pytest.raises(ArtifactIntegrityError, match="build metadata"):
        store.get(key, key_tensors=source, metadata={"kind": "swiglu"})
