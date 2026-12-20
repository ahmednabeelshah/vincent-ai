import concurrent.futures
import tempfile
import threading
import unittest
from pathlib import Path

from experiments.vincent_unified.v31_custody import CheckpointCAS, ExecutionLease, RemoteCASAdapter


class Custody(unittest.TestCase):
    def test_cas_readback_idempotence_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas", storage_budget_bytes=64)
            payload = b"checkpoint"
            digest = cas.put(payload)
            self.assertEqual(cas.get(digest), payload)
            self.assertEqual(cas.put(payload), digest)
            self.assertEqual(cas.usage_bytes(), len(payload))
            with self.assertRaisesRegex(ValueError, "CAS_STORAGE_BUDGET_EXCEEDED"):
                cas.put(b"x" * 55)

    def test_cas_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas")
            digest = cas.put(b"immutable-parent")
            obj = cas.objects / digest[:2] / digest[2:]
            obj.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "CAS_CORRUPTION"):
                cas.get(digest)

    def test_cas_rejects_permissive_bucket_and_object_links(self):
        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas")
            digest = cas.put(b"protected-checkpoint")
            object_path = cas.objects / digest[:2] / digest[2:]
            bucket = object_path.parent
            import os
            os.chmod(bucket, 0o755)
            with self.assertRaisesRegex(ValueError, "CAS_OBJECT_DIRECTORY_PERMISSIONS"):
                cas.usage_bytes()
            os.chmod(bucket, 0o700)
            alias = Path(d) / "hardlink"
            os.link(object_path, alias)
            with self.assertRaisesRegex(ValueError, "CUSTODY_FILE_PERMISSIONS"):
                cas.get(digest)
            with self.assertRaisesRegex(ValueError, "CAS_OBJECT_TYPE_OWNER_OR_LINKS"):
                cas.usage_bytes()
            alias.unlink()
            self.assertEqual(cas.get(digest), b"protected-checkpoint")

    def test_checkpoint_lineage_and_parent_immutability(self):
        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas")
            parent = cas.put_checkpoint(b"parent", metadata={"stage": "parent"})
            child = cas.put_checkpoint(b"child", parent_manifest_sha256=parent["manifest_sha256"], metadata={"stage": "child"})
            checked = cas.verify_checkpoint(child["manifest_sha256"])
            self.assertEqual(checked["lineage"], [parent["manifest_sha256"], child["manifest_sha256"]])
            self.assertEqual(cas.get(parent["checkpoint_sha256"]), b"parent")
            self.assertEqual(cas.get(child["checkpoint_sha256"]), b"child")

    def test_gc_dry_run_and_authorized_delete_preserve_lineage(self):
        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas")
            parent = cas.put_checkpoint(b"parent")
            child = cas.put_checkpoint(b"child", parent_manifest_sha256=parent["manifest_sha256"])
            orphan = cas.put(b"orphan-object")
            orphan_path = cas.objects / orphan[:2] / orphan[2:]
            import os
            os.utime(orphan_path, (1, 1))
            before = cas.usage_bytes()
            preview = cas.garbage_collect([child["manifest_sha256"]], grace_seconds=0, now=10, dry_run=True)
            self.assertEqual(preview["status"], "DRY_RUN")
            self.assertIn(orphan, preview["candidate_object_sha256"])
            self.assertEqual(cas.usage_bytes(), before)
            with self.assertRaisesRegex(ValueError, "CAS_GC_ROOT_AUTHORITY_REQUIRED"):
                cas.garbage_collect([child["manifest_sha256"]], grace_seconds=0, now=10, dry_run=False)
            deleted = cas.garbage_collect(
                [child["manifest_sha256"]], grace_seconds=0, now=10, dry_run=False,
                verify_roots=lambda roots: tuple(roots) == (child["manifest_sha256"],),
            )
            self.assertEqual(deleted["status"], "DELETED")
            self.assertNotIn(orphan, [digest for digest, _, _, _ in cas._iter_objects()])
            self.assertEqual(cas.verify_checkpoint(child["manifest_sha256"])["lineage"], [parent["manifest_sha256"], child["manifest_sha256"]])

    def test_gc_root_authority_runs_under_cas_publication_lock(self):
        import fcntl
        import os

        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas")
            parent = cas.put_checkpoint(b"parent")
            orphan = cas.put(b"orphan")
            orphan_path = cas.objects / orphan[:2] / orphan[2:]
            os.utime(orphan_path, (1, 1))
            checked_under_lock = []

            def verify_roots(roots):
                fd = os.open(cas.lock_path, os.O_RDWR | os.O_NOFOLLOW)
                try:
                    try:
                        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    except BlockingIOError:
                        checked_under_lock.append(True)
                        return tuple(roots) == (parent["manifest_sha256"],)
                    else:
                        fcntl.flock(fd, fcntl.LOCK_UN)
                        checked_under_lock.append(False)
                        return False
                finally:
                    os.close(fd)

            result = cas.garbage_collect(
                [parent["manifest_sha256"]],
                grace_seconds=0,
                now=10,
                dry_run=False,
                verify_roots=verify_roots,
            )
            self.assertEqual(result["status"], "DELETED")
            self.assertEqual(checked_under_lock, [True])
            self.assertFalse(orphan_path.exists())
            self.assertEqual(
                cas.verify_checkpoint(parent["manifest_sha256"])["lineage"],
                [parent["manifest_sha256"]],
            )

    def test_remote_adapter_uses_injected_immutable_storage(self):
        remote = {}
        def put_if_absent(key, data):
            if key in remote and remote[key] != data:
                raise ValueError("REMOTE_IMMUTABILITY_VIOLATION")
            remote.setdefault(key, data)
        adapter = RemoteCASAdapter("private/vincent", put_if_absent=put_if_absent, get_object=lambda key: remote[key])
        payload = b"protected-checkpoint-standin"
        digest = adapter.put(payload)
        self.assertEqual(adapter.get(digest), payload)
        self.assertTrue(all(k.startswith("private/vincent/") for k in remote))

    def test_remote_corrupt_readback_fails(self):
        adapter = RemoteCASAdapter("custody", put_if_absent=lambda key, data: None, get_object=lambda key: b"wrong")
        with self.assertRaisesRegex(ValueError, "REMOTE_CAS_CORRUPTION"):
            adapter.put(b"checkpoint")

    def test_lease_exclusion_and_release(self):
        with tempfile.TemporaryDirectory() as d:
            first = ExecutionLease(Path(d) / "leases", "native", 30)
            second = ExecutionLease(Path(d) / "leases", "native", 30)
            claim = first.acquire("owner")
            token = claim["token"]
            self.assertEqual(claim["fencing_token"], 1)
            with self.assertRaisesRegex(RuntimeError, "EXECUTION_LEASE_HELD"):
                second.acquire("other")
            self.assertEqual(first.assert_current(token)["fencing_token"], 1)
            first.renew(token)
            first.release(token)
            next_claim = second.acquire("other")
            self.assertEqual(next_claim["fencing_token"], 2)
            second.release(next_claim["token"])

    def test_bad_token_does_not_release_or_renew(self):
        with tempfile.TemporaryDirectory() as d:
            lease = ExecutionLease(Path(d) / "leases", "native")
            token = lease.acquire("owner")["token"]
            with self.assertRaisesRegex(ValueError, "LEASE_TOKEN_MISMATCH"):
                lease.renew("wrong")
            with self.assertRaisesRegex(ValueError, "LEASE_TOKEN_MISMATCH"):
                lease.release("wrong")
            self.assertIsNotNone(lease.renew(token))
            lease.release(token)

    def test_malformed_token_types_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            lease = ExecutionLease(Path(d) / "leases", "native")
            token = lease.acquire("owner")["token"]
            for malformed in (None, 7, b"x" * 48, True, "not-hex-token"):
                with self.subTest(token=malformed):
                    with self.assertRaisesRegex(ValueError, "LEASE_TOKEN_MISMATCH"):
                        lease.assert_current(malformed)
                    with self.assertRaisesRegex(ValueError, "LEASE_TOKEN_MISMATCH"):
                        lease.renew(malformed)
                    with self.assertRaisesRegex(ValueError, "LEASE_TOKEN_MISMATCH"):
                        lease.release(malformed)
            self.assertIsNotNone(lease.assert_current(token))
            lease.release(token)

    def test_expiry_allows_recovery_and_fences_stale_owner(self):
        now = [1_800_000_000]
        clock = lambda: now[0]
        with tempfile.TemporaryDirectory() as d:
            first = ExecutionLease(Path(d) / "leases", "native", 30, clock=clock)
            second = ExecutionLease(Path(d) / "leases", "native", 30, clock=clock)
            stale = first.acquire("owner-a")
            with self.assertRaisesRegex(RuntimeError, "EXECUTION_LEASE_HELD"):
                second.acquire("owner-b")
            now[0] += 30
            current = second.acquire("owner-b")
            self.assertGreater(current["fencing_token"], stale["fencing_token"])
            with self.assertRaisesRegex(RuntimeError, "LEASE_CUSTODY_MISMATCH"):
                first.assert_current(stale["token"])
            with self.assertRaisesRegex(RuntimeError, "LEASE_CUSTODY_MISMATCH"):
                first.renew(stale["token"])
            with self.assertRaisesRegex(RuntimeError, "LEASE_CUSTODY_MISMATCH"):
                first.release(stale["token"])
            second.renew(current["token"])
            second.release(current["token"])

    def test_unreleased_lease_recovers_after_expiry(self):
        now = [1_800_000_000]
        clock = lambda: now[0]
        with tempfile.TemporaryDirectory() as d:
            abandoned = ExecutionLease(Path(d) / "leases", "native", 10, clock=clock)
            abandoned.acquire("interrupted-run")
            recovered = ExecutionLease(Path(d) / "leases", "native", 10, clock=clock)
            now[0] += 10
            token = recovered.acquire("recovery-run")["token"]
            recovered.release(token)

    def test_concurrent_claims_have_one_winner(self):
        with tempfile.TemporaryDirectory() as d:
            barrier = threading.Barrier(2)
            def claim(owner):
                lease = ExecutionLease(Path(d) / "leases", "native", 30)
                barrier.wait(timeout=5)
                try:
                    return ("ok", lease, lease.acquire(owner)["token"])
                except RuntimeError as exc:
                    return (str(exc), lease, None)
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                outcomes = list(pool.map(claim, ("owner-a", "owner-b")))
            winners = [entry for entry in outcomes if entry[0] == "ok"]
            losers = [entry for entry in outcomes if entry[0] == "EXECUTION_LEASE_HELD"]
            self.assertEqual(len(winners), 1)
            self.assertEqual(len(losers), 1)
            winners[0][1].release(winners[0][2])


if __name__ == "__main__":
    unittest.main()
