"""Strict response-body byte budget contracts; offline and no model/network access."""
import io
import threading
import unittest
from unittest.mock import patch

from q480.rangeio import Accounting, ByteBudgetExceeded, RangeClient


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

    def test_range_client_counts_body_and_reserves_overrun_probe(self):
        acct = Accounting(max_bytes=3)
        client = RangeClient("https://example.invalid", "test/repo", "a" * 40, acct=acct, max_retries=1)
        client.resolve = lambda fname, force=False: {"direct": "https://cdn.invalid/file", "size": 100}

        class Response:
            status = 206
            headers = {"Content-Range": "bytes 0-1/100", "Content-Length": "2", "Content-Encoding": "identity"}

            def __init__(self):
                self.body = io.BytesIO(b"ab")

            def geturl(self):
                return "https://cdn.invalid/file"

            def readinto(self, view):
                return self.body.readinto(view)

            def read(self, n=-1):
                return self.body.read(n)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        with patch("urllib.request.urlopen", return_value=Response()) as open_url:
            self.assertEqual(bytes(client.get_range("weights.safetensors", 0, 2)), b"ab")
            open_url.assert_called_once()
        snap = acct.snapshot()
        self.assertEqual(snap["response_body_bytes"], 2)
        self.assertEqual(snap["reserved_response_body_bytes"], 0)
        self.assertEqual(snap["remaining_response_body_bytes"], 1)

    def test_range_client_rejects_before_network_when_budget_too_small(self):
        acct = Accounting(max_bytes=2)
        client = RangeClient("https://example.invalid", "test/repo", "a" * 40, acct=acct, max_retries=1)
        client.resolve = lambda fname, force=False: {"direct": "https://cdn.invalid/file", "size": 100}
        with patch("urllib.request.urlopen") as open_url:
            with self.assertRaises(ByteBudgetExceeded):
                client.get_range("weights.safetensors", 0, 2)
            open_url.assert_not_called()
        self.assertEqual(acct.snapshot()["response_body_bytes"], 0)

    def test_unlimited_default_preserves_existing_behavior(self):
        acct = Accounting()
        acct.reserve(100)
        acct.consume(100)
        snap = acct.snapshot()
        self.assertIsNone(snap["max_response_body_bytes"])
        self.assertEqual(snap["response_body_bytes"], 100)


if __name__ == "__main__":
    unittest.main()
