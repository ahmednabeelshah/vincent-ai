import concurrent.futures
import tempfile
import threading
import unittest
from pathlib import Path

from experiments.vincent_unified.v31_custody import CheckpointCAS, ExecutionLease


class Custody(unittest.TestCase):
    def test_cas_readback_and_idempotent_put(self):
        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas")
            payload = b"checkpoint"
            digest = cas.put(payload)
            self.assertEqual(cas.get(digest), payload)
            self.assertEqual(cas.put(payload), digest)

    def test_cas_corruption_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            cas = CheckpointCAS(Path(d) / "cas")
            payload = b"immutable-parent"
            digest = cas.put(payload)
            obj = cas.objects / digest[:2] / digest[2:]
            obj.chmod(0o600)
            obj.write_bytes(b"tampered")
            with self.assertRaisesRegex(ValueError, "CAS_CORRUPTION"):
                cas.get(digest)

    def test_lease_exclusion_and_release(self):
        with tempfile.TemporaryDirectory() as d:
            a = ExecutionLease(Path(d) / "leases", "native", 30)
            b = ExecutionLease(Path(d) / "leases", "native", 30)
            token = a.acquire("owner")["token"]
            with self.assertRaisesRegex(RuntimeError, "EXECUTION_LEASE_HELD"):
                b.acquire("other")
            a.renew(token)
            a.release(token)
            next_token = b.acquire("other")["token"]
            b.release(next_token)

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

    def test_expiry_allows_recovery_and_fences_stale_owner(self):
        now = [1_800_000_000]
        clock = lambda: now[0]
        with tempfile.TemporaryDirectory() as d:
            first = ExecutionLease(Path(d) / "leases", "native", 30, clock=clock)
            second = ExecutionLease(Path(d) / "leases", "native", 30, clock=clock)
            stale = first.acquire("owner-a")["token"]
            with self.assertRaisesRegex(RuntimeError, "EXECUTION_LEASE_HELD"):
                second.acquire("owner-b")
            now[0] += 30
            current = second.acquire("owner-b")["token"]
            with self.assertRaisesRegex(RuntimeError, "LEASE_CUSTODY_MISMATCH"):
                first.renew(stale)
            with self.assertRaisesRegex(RuntimeError, "LEASE_CUSTODY_MISMATCH"):
                first.release(stale)
            second.renew(current)
            second.release(current)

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
