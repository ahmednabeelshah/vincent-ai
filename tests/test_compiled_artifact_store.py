import os
import stat
import struct
import hashlib
import json
import multiprocessing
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
def test_safetensors_round_trip_preserves_tensor_values_and_metadata(tmp_path, dtype):
    store = CompiledArtifactStore(tmp_path / "cache")
    tensors = {"gate": torch.arange(12).reshape(3, 4).to(dtype), "biasless": torch.ones(2, dtype=dtype)}
    metadata = {"kind": "swiglu", "format": "bridge-fold-v1"}
    key = generate_key(tensors, metadata)
    assert store.get(key) is None
    assert store.put(key, tensors, metadata) is True
    loaded = store.get(key, metadata=metadata)
    assert set(loaded) == set(tensors)
    for name in tensors:
        assert torch.equal(loaded[name], tensors[name].cpu())
        assert loaded[name].dtype == tensors[name].dtype
    assert list((tmp_path / "cache").glob("*.tmp")) == []
    assert len(list((tmp_path / "cache").glob("*.vca"))) == 1
    store.close()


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
    store.close()


def test_store_rejects_corrupt_header_and_does_not_treat_it_as_a_miss(tmp_path):
    store = CompiledArtifactStore(tmp_path / "cache")
    key = generate_key({"x": torch.ones(2)})
    path = Path(tmp_path / "cache" / (key + ".vca"))
    path.write_bytes(b"not-a-cache")
    with pytest.raises(ArtifactIntegrityError):
        store.get(key)
    store.close()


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
    with pytest.raises(ValueError, match="source tensor contents"):
        store.get(key, key_tensors=source, metadata={"kind": "swiglu"})
    store.close()


def test_symlink_cache_entry_is_rejected_without_reading_or_modifying_target(tmp_path):
    root = tmp_path / "cache"
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"private outside data")
    store = CompiledArtifactStore(root)
    source = {"x": torch.ones(1)}
    key = generate_key(source)
    entry = root / (key + ".vca")
    entry.symlink_to(outside)
    with pytest.raises(ArtifactIntegrityError, match="symlink"):
        store.get(key)
    with pytest.raises(ArtifactIntegrityError, match="regular"):
        store.put(key, source)
    assert outside.read_bytes() == b"private outside data"
    assert entry.is_symlink()
    store.close()


def test_nonregular_fifo_cache_entry_is_rejected_without_blocking(tmp_path):
    root = tmp_path / "cache"
    store = CompiledArtifactStore(root)
    source = {"x": torch.ones(1)}
    key = generate_key(source)
    os.mkfifo(root / (key + ".vca"))
    with pytest.raises(ArtifactIntegrityError, match="regular"):
        store.get(key)
    with pytest.raises(ArtifactIntegrityError, match="regular"):
        store.put(key, {"x": torch.ones(1)})
    store.close()


def test_cache_root_symlink_is_rejected(tmp_path):
    real = tmp_path / "real-cache"
    real.mkdir()
    link = tmp_path / "cache-link"
    link.symlink_to(real, target_is_directory=True)
    with pytest.raises(ValueError, match="non-symlink"):
        CompiledArtifactStore(link)


def test_safetensors_malformed_payload_is_rejected_after_valid_checksum(tmp_path):
    import vincent.neural_fusion.compiled_artifact_store as module
    store = CompiledArtifactStore(tmp_path / "cache")
    source = {"x": torch.tensor([1.0, 2.0])}
    key = generate_key(source)
    payload = b"not a safetensors payload"
    header = {
        "schema": module._SCHEMA,
        "key": key,
        "metadata": {},
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "tensors": {"x": {"dtype": "torch.float32", "shape": [2]}},
    }
    encoded = module._canonical(header)
    (tmp_path / "cache" / (key + ".vca")).write_bytes(
        module._MAGIC + struct.pack(">Q", len(encoded)) + encoded + payload
    )
    with pytest.raises(ArtifactIntegrityError, match="decoded or verified"):
        store.get(key)
    store.close()


def _publish_cache_worker(root, key, tensors, barrier, results):
    store = CompiledArtifactStore(root)
    barrier.wait(timeout=10)
    try:
        results.put(("published", store.put(key, tensors, {"format": "bridge-fold-v1"})))
    except ArtifactIntegrityError:
        results.put(("rejected", False))
    finally:
        store.close()


def test_concurrent_publishers_never_replace_a_completed_artifact(tmp_path):
    tensors = {"folded": torch.arange(4096, dtype=torch.float32).reshape(64, 64)}
    key = generate_key(tensors, {"format": "bridge-fold-v1"})
    ctx = multiprocessing.get_context("fork")
    barrier, results = ctx.Barrier(2), ctx.Queue()
    workers = [ctx.Process(target=_publish_cache_worker,
                           args=(str(tmp_path / "cache"), key, tensors, barrier, results))
               for _ in range(2)]
    for process in workers:
        process.start()
    for process in workers:
        process.join(15)
    assert all(not process.is_alive() for process in workers)
    assert [process.exitcode for process in workers] == [0, 0]
    outcomes = [results.get(timeout=2) for _ in workers]
    assert sum(kind == "published" for kind, _ in outcomes) == 1, outcomes
    store = CompiledArtifactStore(tmp_path / "cache")
    loaded = store.get(key, key_tensors=tensors, metadata={"format": "bridge-fold-v1"})
    assert torch.equal(loaded["folded"], tensors["folded"])
    assert len(list((tmp_path / "cache").glob("*.vca"))) == 1
    assert list((tmp_path / "cache").glob("*.tmp")) == []
    store.close()
