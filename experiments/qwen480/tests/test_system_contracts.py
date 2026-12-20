"""Offline contract tests for isolated agent, integration and research-controller primitives."""
import json
import os

import pytest

from q480.agentic import (
    ResearchMemory, decompose_task, retrieve_repository_context, test_driven_repair as run_test_driven_repair,
)
from q480.controller import (
    DurableTaskQueue, cadence_estimate, promotion_gate, resource_admitted,
)
from q480.integration import (
    knowledge_transfer_gate, result_acceptance_gate, validate_checkpoint_continuity,
    validate_result_envelope, validate_task_envelope,
)


SHA = "a" * 40
SHA_B = "b" * 40
HASH = "c" * 64


def valid_task():
    return {
        "task_id": "research-001",
        "request": "Review an isolated synthetic parity regression",
        "repository": "owner/repository",
        "branch": "research/example",
        "base_sha": SHA,
        "operation": "run_bounded_offline_ci",
        "target": "isolated_research",
    }


def test_context_retrieval_is_bounded_and_rejects_escape(tmp_path):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "note.md").write_text("verified fixture", encoding="utf-8")
    result = retrieve_repository_context(tmp_path, ["docs/note.md"], max_bytes=100)
    assert result["files"]["docs/note.md"] == "verified fixture"
    assert result["file_count"] == 1
    with pytest.raises(ValueError, match="traversal"):
        retrieve_repository_context(tmp_path, ["../secret"])
    with pytest.raises(ValueError, match="budget"):
        retrieve_repository_context(tmp_path, ["docs/note.md"], max_bytes=2)


def test_context_retrieval_rejects_symlink_escape(tmp_path):
    outside = tmp_path.parent / "outside-vincent-fixture.txt"
    outside.write_text("must not read", encoding="utf-8")
    link = tmp_path / "escape.txt"
    try:
        link.symlink_to(outside)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError, match="escapes"):
        retrieve_repository_context(tmp_path, ["escape.txt"])
    outside.unlink()


def test_task_decomposition_repair_loop_and_rollback():
    plan = decompose_task("Repair one failing offline regression")
    assert plan["steps"][0] == "retrieve_allowlisted_repository_context"
    result = run_test_driven_repair(
        "bad",
        test_runner=lambda candidate: {"passed": candidate == "fixed"},
        repair=lambda candidate, outcome: {"bad": "half", "half": "fixed"}[candidate],
        independent_verifier=lambda candidate: candidate == "fixed",
        max_attempts=3,
    )
    assert result["status"] == "verified"
    assert result["candidate"] == "fixed"
    assert len(result["attempts"]) == 3

    rolled = []
    rejected = run_test_driven_repair(
        "baseline", test_runner=lambda _: False, repair=lambda candidate, _: candidate + "x",
        independent_verifier=lambda _: False, max_attempts=2, rollback=rolled.append,
    )
    assert rejected["status"] == "rejected"
    assert rejected["candidate"] == "baseline"
    assert rejected["rolled_back"]
    assert rolled == ["baseline"]


def test_research_memory_is_durable_and_size_bounded(tmp_path):
    path = tmp_path / "research" / "memory.json"
    memory = ResearchMemory(path, max_bytes=4096)
    memory.put("prefetch", {"result": "synthetic_only", "run": 50571855787})
    restored = ResearchMemory(path)
    assert restored.get("prefetch")["result"] == "synthetic_only"
    assert json.loads(path.read_text("utf-8"))["schema"] == 1
    with pytest.raises(ValueError, match="too large"):
        memory.put("large", "x" * 9000)


def test_task_and_result_contracts_fail_closed():
    task = valid_task()
    assert validate_task_envelope(task)["task_id"] == task["task_id"]
    with pytest.raises(ValueError, match="production"):
        validate_task_envelope({**task, "branch": "main"})
    with pytest.raises(ValueError, match="allowlisted"):
        validate_task_envelope({**task, "operation": "deploy"})
    result = {
        "task_id": task["task_id"], "status": "completed", "commit_sha": SHA_B,
        "evidence": ["actions://run/123"], "tests_passed": True,
        "independent_review": "approved",
    }
    assert validate_result_envelope(task, result)["status"] == "completed"
    assert result_acceptance_gate(task, result)["accepted"]
    with pytest.raises(ValueError, match="mismatch"):
        validate_result_envelope(task, {**result, "task_id": "other"})


def test_knowledge_transfer_and_checkpoint_continuity_gates():
    evidence = {
        "data_classification": "public_synthetic", "commit_sha": SHA,
        "artifact_sha256": HASH, "tests_passed": True, "human_review": "approved",
    }
    assert knowledge_transfer_gate(evidence)["accepted"]
    assert not knowledge_transfer_gate({**evidence, "human_review": "pending"})["accepted"]

    identity = {
        "model_revision": "fixture-rev", "config_sha256": HASH,
        "tokenizer_sha256": "d" * 64, "prompt_sha256": "e" * 64,
        "attention": "sdpa",
    }
    observed = {**identity, "next_layer": 2, "next_token_position": 17}
    valid = validate_checkpoint_continuity(identity, observed, layer_count=3)
    assert valid["resumable"]
    mismatch = validate_checkpoint_continuity(identity, {**observed, "model_revision": "other"},
                                              layer_count=3)
    assert not mismatch["resumable"] and not mismatch["identity_match"]
    invalid_cursor = validate_checkpoint_continuity(identity, {**observed, "next_layer": 4},
                                                    layer_count=3)
    assert not invalid_cursor["resumable"]


def test_durable_queue_deduplicates_prioritizes_and_recovers(tmp_path):
    queue = DurableTaskQueue(tmp_path / "queue.json")
    resources = {"accelerator": "cpu", "cost_usd": 0, "cpu_cores": 2,
                 "memory_mib": 1024, "network_class": "public_synthetic"}
    assert queue.enqueue("low", {"request": "low", "resources": resources}, priority=1, now_ms=1)["inserted"]
    assert queue.enqueue("high", {"request": "high", "resources": resources}, priority=9, now_ms=2)["inserted"]
    assert queue.enqueue("high", {"request": "high", "resources": resources}, priority=9, now_ms=2)["duplicate"]
    with pytest.raises(ValueError, match="collision"):
        queue.enqueue("high", {"request": "changed", "resources": resources}, priority=9, now_ms=2)

    caps = {"cpu_cores": 4, "memory_mib": 4096}
    first = queue.claim("worker-A", now_ms=100, lease_ms=10, caps=caps)
    assert first["task_id"] == "high"
    with pytest.raises(ValueError, match="owner mismatch"):
        queue.complete("high", "worker-B", {"ok": True}, lease_id=first["lease_id"], fence=first["attempts"], now_ms=101)
    assert queue.recover_expired(now_ms=111) == ["high"]
    resumed = queue.claim("worker-B", now_ms=112, lease_ms=10, caps=caps)
    assert resumed["task_id"] == "high" and resumed["attempts"] == 2
    queue.fail("high", "worker-B", "transient", lease_id=resumed["lease_id"], fence=resumed["attempts"], now_ms=112, retryable=True)
    retry = queue.claim("worker-C", now_ms=113, lease_ms=10, caps=caps)
    assert retry["task_id"] == "high"
    queue.complete("high", "worker-C", {"verified": True}, lease_id=retry["lease_id"], fence=retry["attempts"], now_ms=114)
    assert queue.snapshot()["tasks"]["high"]["status"] == "completed"


def test_resource_admission_and_promotion_gate():
    caps = {"cpu_cores": 4, "memory_mib": 8192}
    good = {"accelerator": "cpu", "cost_usd": 0, "cpu_cores": 4,
            "memory_mib": 4096, "network_class": "public_synthetic"}
    assert resource_admitted(good, caps)
    assert not resource_admitted({**good, "accelerator": "gpu"}, caps)
    assert not resource_admitted({**good, "cost_usd": 0.01}, caps)
    assert not resource_admitted({**good, "network_class": "private_weights"}, caps)
    proof = {"ci": "success", "parity": "exact", "independent_review": "approved",
             "commit_sha": SHA}
    assert promotion_gate(proof, target="isolated_research")["status"] == "eligible_for_isolated_review"
    assert promotion_gate(proof, target="production")["status"] == "blocked"
    assert promotion_gate(proof, target="controller_activation")["status"] == "blocked"


def test_cadence_estimate_keeps_actual_feasibility_unproven():
    kwargs = {
        "prompt_bytes": 960_000_000_000,
        "decode_bytes_per_token": 69_082_553_344,
        "bandwidth_bytes_per_second": 363_020_000,
        "output_tokens": 100,
    }
    fifteen = cadence_estimate(**kwargs, deadline_minutes=15)
    thirty = cadence_estimate(**kwargs, deadline_minutes=30)
    assert fifteen["status"] == "blocked"
    assert thirty["status"] == "blocked"
    assert not fifteen["actual_full_model_feasibility_proven"]
    assert not thirty["controller_activation_authorized"]
    assert fifteen["transfer_seconds"] > 15000


def test_queue_expiry_reclaim_same_id_and_replay_fail_closed(tmp_path):
    path = tmp_path / "queue.json"
    q = DurableTaskQueue(path)
    caps = {"cpu_cores": 1, "memory_mib": 64}
    q.enqueue("task", {"request": "synthetic"})
    lease = q.claim("same-worker", now_ms=100, lease_ms=10, caps=caps)
    def complete(queue, l, now):
        return queue.complete("task", "same-worker", {"verified": True},
                              lease_id=l["lease_id"], fence=l["attempts"], now_ms=now)
    with pytest.raises(ValueError, match="expired"):
        complete(q, lease, 110)
    with pytest.raises(ValueError, match="owner mismatch"):
        complete(q, lease, 109)

    # Independent reopen retains the monotonic clock and per-task fence.
    reopened = DurableTaskQueue(path)
    with pytest.raises(ValueError, match="regressed"):
        reopened.claim("same-worker", now_ms=109, lease_ms=10, caps=caps)
    new = reopened.claim("same-worker", now_ms=111, lease_ms=10, caps=caps)
    assert new["attempts"] == lease["attempts"] + 1
    assert new["lease_id"] != lease["lease_id"]
    with pytest.raises(ValueError, match="identity or fence"):
        complete(reopened, lease, 112)
    with pytest.raises(ValueError, match="identity or fence"):
        complete(reopened, {**new, "attempts": lease["attempts"]}, 112)
    assert reopened.snapshot()["tasks"]["task"]["status"] == "running"
    assert complete(reopened, new, 112)["status"] == "completed"
    with pytest.raises(ValueError, match="owner mismatch"):
        complete(reopened, new, 113)


def test_queue_concurrent_claim_only_one_winner(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    path = tmp_path / "queue.json"
    DurableTaskQueue(path).enqueue("only", {"request": "synthetic"})
    caps = {"cpu_cores": 1, "memory_mib": 64}
    def claim(index):
        return DurableTaskQueue(path).claim(f"worker-{index}", now_ms=100, lease_ms=10, caps=caps)
    with ThreadPoolExecutor(max_workers=8) as pool:
        leases = [lease for lease in pool.map(claim, range(8)) if lease is not None]
    assert len(leases) == 1
    assert leases[0]["attempts"] == 1
