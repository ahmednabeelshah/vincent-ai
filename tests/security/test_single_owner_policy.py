import pytest

from vincent.security.single_owner_policy import (
    AuthorizationError, FenceRoot, NonceRegistry, validate_manifest,
)


def manifest(**overrides):
    value = {
        "policy_version": "1.0-draft",
        "nonce": "00112233445566778899aabbccddeeff",
        "action": "train-candidate",
        "commit": "a" * 40,
        "source_sha256": "b" * 64,
        "checkpoint_sha256": "c" * 64,
        "dataset_revisions": [],
        "namespace": "research/vincent-candidate",
        "object_prefix": "staging/gen-0001/",
        "max_read_bytes": 1000,
        "max_write_bytes": 2000,
        "deadline_seconds": 3600,
        "expires_at": 2000,
        "policy_epoch": 7,
        "key_id": "owner-key-v1",
        "signature": "test-signature",
        "constraints": {"paid_compute": False, "gpu": False, "main": False,
                        "production": False, "mutate_parent": False, "quantize": False,
                        "prune": False, "distill": False},
    }
    value.update(overrides)
    return value


def verify(payload, key_id, signature):
    return bool(payload) and key_id == "owner-key-v1" and signature == "test-signature"


def test_valid_owner_authorization_is_accepted():
    digest = validate_manifest(manifest(), verify_signature=verify, current_epoch=7,
                               allowed_commit="a" * 40, allowed_namespace="research/vincent-candidate", now=1000)
    assert len(digest) == 64


@pytest.mark.parametrize("overrides,match", [
    ({"expires_at": 999}, "expired"),
    ({"policy_epoch": 6}, "stale policy epoch"),
    ({"source_sha256": "bad"}, "invalid source_sha256"),
    ({"namespace": "production"}, "namespace is not allowlisted"),
    ({"object_prefix": "published/gen-1/"}, "staging"),
    ({"max_write_bytes": -1}, "invalid max_write_bytes"),
    ({"constraints": {"gpu": True}}, "forbidden execution constraint"),
    ({"dataset_revisions": "mutable-main"}, "pinned list"),
    ({"signature": "tampered"}, "signature invalid"),
])
def test_authorization_rejects_invalid_or_unsafe_manifest(overrides, match):
    with pytest.raises(AuthorizationError, match=match):
        validate_manifest(manifest(**overrides), verify_signature=verify, current_epoch=7,
                          allowed_commit="a" * 40, allowed_namespace="research/vincent-candidate", now=1000)


def test_nonce_replay_is_rejected():
    registry = NonceRegistry()
    registry.consume("00112233445566778899aabbccddeeff")
    with pytest.raises(AuthorizationError, match="replay"):
        registry.consume("00112233445566778899aabbccddeeff")


def test_only_one_writer_lease_can_be_active():
    root = FenceRoot()
    fence = root.acquire(expected_revision=0, lease_id="lease-a", writer="vincent-checkpoint-writer")
    with pytest.raises(AuthorizationError, match="already active"):
        root.acquire(expected_revision=0, lease_id="lease-b", writer="vincent-checkpoint-writer")
    assert fence == 1


def test_stale_fence_is_rejected():
    root = FenceRoot()
    fence = root.acquire(expected_revision=0, lease_id="lease-a", writer="vincent-checkpoint-writer")
    with pytest.raises(AuthorizationError, match="stale"):
        root.commit(lease_id="lease-a", writer="vincent-checkpoint-writer", fence=fence - 1)


def test_commit_requires_exact_writer_and_lease():
    root = FenceRoot()
    fence = root.acquire(expected_revision=0, lease_id="lease-a", writer="vincent-checkpoint-writer")
    with pytest.raises(AuthorizationError, match="stale"):
        root.commit(lease_id="lease-a", writer="vincent-cpu-worker", fence=fence)
    assert root.commit(lease_id="lease-a", writer="vincent-checkpoint-writer", fence=fence) == 1
