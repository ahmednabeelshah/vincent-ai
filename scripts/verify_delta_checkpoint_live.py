"""Small, isolated live check for the dedicated Vincent checkpoint Volume.

The script never touches model checkpoints or the production pointer. It uses
only a namespaced synthetic fixture under verification/cross-run and a unique
per-run namespace for the concurrent-writer probe.
"""
from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import torch

from vincent.checkpoint_sync import CASConflictError, IncrementalCheckpointSync
from vincent.delta_checkpoint_store import DeltaVolumeStorageAdapter


def _fixture_state():
    torch.manual_seed(20261224)
    base = {
        "layer.weight": torch.arange(12, dtype=torch.float32).reshape(3, 4),
        "layer.bias": torch.tensor([0.125, -0.25, 0.5], dtype=torch.float32),
    }
    optimizer = {
        "state": {
            "step": torch.tensor(11, dtype=torch.int64),
            "exp_avg": torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32),
        },
        "param_groups": [{"lr": 0.001, "betas": (0.9, 0.999)}],
    }
    rng = {"torch_cpu": torch.get_rng_state().clone()}
    expected = {
        "layer.weight": base["layer.weight"] + 0.375,
        "layer.bias": base["layer.bias"],
        "expansion.extra": torch.tensor([3.0, 4.0, 5.0], dtype=torch.float32),
    }
    return base, optimizer, rng, expected


def _assert_restore(sync: IncrementalCheckpointSync):
    restored = sync.restore_training_state("v1")
    _, optimizer, rng, expected = _fixture_state()
    if restored["manifest"].training_step != 17:
        raise AssertionError("training step mismatch")
    if set(restored["weights"]) != set(expected):
        raise AssertionError("restored tensor inventory mismatch")
    for key, tensor in expected.items():
        if not torch.equal(restored["weights"][key], tensor):
            raise AssertionError("exact tensor restoration mismatch: " + key)
    got_optimizer = restored["optimizer_state"]
    if got_optimizer["state"]["step"].item() != optimizer["state"]["step"].item():
        raise AssertionError("optimizer step mismatch")
    if not torch.equal(got_optimizer["state"]["exp_avg"], optimizer["state"]["exp_avg"]):
        raise AssertionError("optimizer moment mismatch")
    if not torch.equal(restored["rng_state"]["torch_cpu"], rng["torch_cpu"]):
        raise AssertionError("RNG state mismatch")
    if sync.live_promotion_enabled:
        raise AssertionError("live promotion unexpectedly enabled")
    return {
        "manifest_version": restored["manifest"].version,
        "training_step": restored["manifest"].training_step,
        "reconstructed_sha256": restored["manifest"].reconstructed_sha256,
        "optimizer_sha256": restored["manifest"].optimizer_sha256,
        "rng_sha256": restored["manifest"].rng_state_sha256,
        "tensor_count": len(restored["weights"]),
    }


def _seed_or_restore_cross_run():
    writer = DeltaVolumeStorageAdapter.from_environment_with_namespace("verification/cross-run")
    sync = IncrementalCheckpointSync(writer, live_promotion_enabled=False)
    if writer.exists("versions/v1/manifest.json"):
        receipt = _assert_restore(
            IncrementalCheckpointSync(
                DeltaVolumeStorageAdapter.from_environment_with_namespace("verification/cross-run"),
                live_promotion_enabled=False,
            )
        )
        return "CROSS_RUN_RESTORE_PASS", receipt

    base, optimizer, rng, _ = _fixture_state()
    sync.init_base_checkpoint("v0", base, architecture_metadata={"fixture": "synthetic-small-tensor"})
    sync.save_delta_checkpoint(
        version="v1",
        parent_version="v0",
        modified_tensors={"layer.weight": base["layer.weight"] + 0.375},
        expanded_tensors={"expansion.extra": torch.tensor([3.0, 4.0, 5.0], dtype=torch.float32)},
        optimizer_state=optimizer,
        rng_state=rng,
        training_step=17,
        architecture_metadata={"fixture": "synthetic-small-tensor"},
        scientific_acceptance=False,
        author_agent="frontier-coordinator",
    )
    receipt = _assert_restore(
        IncrementalCheckpointSync(
            DeltaVolumeStorageAdapter.from_environment_with_namespace("verification/cross-run"),
            live_promotion_enabled=False,
        )
    )
    return "CROSS_RUN_SEED_PASS", receipt


def _test_concurrent_writers(run_namespace: str):
    adapter = DeltaVolumeStorageAdapter.from_environment_with_namespace(run_namespace)
    initial = {
        "protocol_version": "2.0.0",
        "active_version": "race-base",
        "sha256": "0" * 64,
        "generation": 0,
        "previous_version": None,
    }
    initial_etag = adapter.compare_and_swap_bytes(
        "active_pointer.json", None, json.dumps(initial, sort_keys=True).encode("utf-8")
    )
    _, etag = adapter.read_with_etag("active_pointer.json")
    if not etag or etag != initial_etag:
        raise AssertionError("Delta pointer read-back hash differs from the committed initial version")
    barrier = threading.Barrier(2)
    results = []
    lock = threading.Lock()

    def contender(version: str, digest: str):
        pointer = {
            "protocol_version": "2.0.0",
            "active_version": version,
            "sha256": digest,
            "generation": 1,
            "previous_version": "race-base",
        }
        barrier.wait(timeout=10)
        try:
            adapter.compare_and_swap_bytes(
                "active_pointer.json", etag, json.dumps(pointer, sort_keys=True).encode("utf-8")
            )
            verdict = "committed"
        except CASConflictError as exc:
            verdict = "conflict:" + str(exc)
        with lock:
            results.append(verdict)

    workers = [
        threading.Thread(target=contender, args=("race-a", "a" * 64)),
        threading.Thread(target=contender, args=("race-b", "b" * 64)),
    ]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(timeout=30)
    if any(worker.is_alive() for worker in workers):
        raise AssertionError("concurrent writer probe timed out")
    categories = sorted(result.split(":", 1)[0] for result in results)
    if categories != ["committed", "conflict"]:
        raise AssertionError("Delta log did not serialize competing writers: " + repr(results))
    pointer, etag_after = adapter.read_with_etag("active_pointer.json")
    state = json.loads(pointer.decode("utf-8"))
    if not etag_after or state.get("generation") != 1:
        raise AssertionError("concurrent writer result is not a single generation")
    return {
        "writers": 2,
        "commits": 1,
        "conflicts": 1,
        "generation": 1,
        "conflict_reason": next((r.split(":", 1)[1] for r in results if r.startswith("conflict:")), ""),
    }


def main():
    required = (
        "DATABRICKS_HOST",
        "DATABRICKS_CHECKPOINT_CLIENT_ID",
        "DATABRICKS_CHECKPOINT_CLIENT_SECRET",
        "DATABRICKS_CHECKPOINT_VOLUME",
    )
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise SystemExit("Missing checkpoint configuration: " + ", ".join(missing))
    adapter = DeltaVolumeStorageAdapter.from_environment()
    # A small authenticated metadata read verifies the exact dedicated Volume.
    # This root-level namespace check does not list or read any other Volume.
    adapter._ensure_directory(adapter.volume_base_path + "/verification")
    run_id = os.environ.get("GITHUB_RUN_ID", "manual")
    attempt = os.environ.get("GITHUB_RUN_ATTEMPT", "1")
    concurrency = _test_concurrent_writers(f"verification/concurrency-{run_id}-{attempt}")
    verdict, restoration = _seed_or_restore_cross_run()
    active = DeltaVolumeStorageAdapter.from_environment_with_namespace("verification/cross-run")
    pointer, pointer_etag = active.read_with_etag("active_pointer.json")
    if pointer is None or not pointer_etag:
        raise AssertionError("Delta pointer missing after successful checkpoint write")
    pointer_data = json.loads(pointer.decode("utf-8"))
    if pointer_data.get("active_version") != "v0":
        raise AssertionError("Candidate unexpectedly promoted; production promotion is disabled")
    receipt = {
        "verdict": verdict,
        "oauth": "M2M_TOKEN_AND_FILES_API_AUTHENTICATED",
        "files_api": "2.0",
        "delta_pointer": "IMMUTABLE_COMMIT_LOG",
        "volume": os.environ["DATABRICKS_CHECKPOINT_VOLUME"],
        "cross_run_namespace": "verification/cross-run",
        "cross_run_restoration": restoration,
        "concurrent_writer_test": concurrency,
        "active_generation": pointer_data.get("generation"),
        "live_promotion_enabled": False,
        "original_checkpoint_touched": False,
        "claude_volume_accessed": False,
        "cpu_jobs_submitted": 0,
    }
    print("VINCENT_DELTA_CHECKPOINT_RECEIPT " + json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
