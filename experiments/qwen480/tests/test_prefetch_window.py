"""Bounded look-ahead scheduling contracts; no external model or network access."""
import threading
import unittest

from q480.rangeio import TensorStore


class Client:
    pass


class PrefetchWindowTests(unittest.TestCase):
    def make_store(self, *, workers=1, window=1):
        store = TensorStore(Client(), {"a": "shard-a", "b": "shard-b"},
                            workers=workers, prefetch_window=window)
        store._load = lambda names: {name: name.upper() for name in names}
        return store

    def test_window_rejects_excess_lookahead_but_demand_falls_back(self):
        store = self.make_store(workers=1, window=1)
        entered = threading.Event()
        release = threading.Event()

        def slow_load(names):
            if names == ["a"]:
                entered.set()
                release.wait(2)
            return {name: name.upper() for name in names}

        store._load = slow_load
        try:
            store.prefetch(["a"])
            self.assertTrue(entered.wait(1))
            store.prefetch(["b"])
            self.assertEqual(store.prefetch_skipped, 1)
            self.assertEqual(store.get_many(["b"]), ["B"])
        finally:
            release.set()
            store.pool.shutdown(wait=True, cancel_futures=True)

    def test_zero_window_keeps_demand_reads_functional(self):
        store = self.make_store(workers=1, window=0)
        try:
            self.assertEqual(store.get_many(["a", "b"]), ["A", "B"])
            self.assertEqual(store.prefetch_skipped, 2)
        finally:
            store.pool.shutdown(wait=True, cancel_futures=True)

    def test_stale_queued_lookahead_can_be_cancelled(self):
        store = self.make_store(workers=1, window=1)
        entered = threading.Event()
        release = threading.Event()
        blocker = store.pool.submit(lambda: (entered.set(), release.wait(2)))
        try:
            self.assertTrue(entered.wait(1))
            store.prefetch(["a"])
            self.assertEqual(store.cancel_stale_prefetch([]), 1)
            self.assertNotIn("a", store.pending)
        finally:
            release.set()
            blocker.result(timeout=2)
            store.pool.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    unittest.main()
