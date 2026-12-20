"""Strict response-body byte budget contracts; offline and no model/network access."""
import threading
import unittest

from q480.rangeio import Accounting, ByteBudgetExceeded


class ResponseByteBudgetTests(unittest.TestCase):
    def test_reservations_prevent_concurrent_oversubscription(self):
        acct = Accounting(max_bytes=10)
        barrier = threading.Barrier(3)
        results = []

        def reserve():
            barrier.wait()
            try:
                acct.reserve(6)
                results.append("reserved")
            except ByteBudgetExceeded:
                results.append("blocked")

        threads = [threading.Thread(target=reserve) for _ in range(2)]
        for thread in threads:
            thread.start()
        barrier.wait()
        for thread in threads:
            thread.join()
        self.assertCountEqual(results, ["reserved", "blocked"])
        self.assertEqual(acct.snapshot()["reserved_response_body_bytes"], 6)
        acct.consume(6)
        self.assertEqual(acct.snapshot()["response_body_bytes"], 6)
        self.assertEqual(acct.snapshot()["remaining_response_body_bytes"], 4)

    def test_partial_reads_count_and_release_unused_reservation(self):
        acct = Accounting(max_bytes=8)
        acct.reserve(7)
        acct.consume(3)
        acct.release(4)
        snap = acct.snapshot()
        self.assertEqual(snap["response_body_bytes"], 3)
        self.assertEqual(snap["reserved_response_body_bytes"], 0)
        self.assertEqual(snap["remaining_response_body_bytes"], 5)

    def test_budget_rejects_before_any_bytes_are_read(self):
        acct = Accounting(max_bytes=8)
        with self.assertRaises(ByteBudgetExceeded):
            acct.reserve(9)
        snap = acct.snapshot()
        self.assertEqual(snap["response_body_bytes"], 0)
        self.assertEqual(snap["reserved_response_body_bytes"], 0)

    def test_unlimited_default_preserves_existing_behavior(self):
        acct = Accounting()
        acct.reserve(100)
        acct.consume(100)
        snap = acct.snapshot()
        self.assertIsNone(snap["max_response_body_bytes"])
        self.assertEqual(snap["response_body_bytes"], 100)


if __name__ == "__main__":
    unittest.main()
