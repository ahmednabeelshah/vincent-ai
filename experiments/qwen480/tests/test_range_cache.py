import tempfile
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from q480.range_cache import RangeCache

class Source:
    revision = "a" * 40
    def __init__(self):
        self.bytes = 0
        self.resolves = 0
        self.corrupt = False
    def resolve(self, name, force=False):
        self.resolves += int(force)
    def get_range(self, name, start, length):
        self.bytes += length
        return bytearray(((i + int(self.corrupt)) % 251 for i in range(start, start + length)))

class Tests(unittest.TestCase):
    def test_repeat_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 16, reserve=0)
            first = cache.get_range("a", 0, 8)
            self.assertEqual(first, cache.get_range("a", 0, 8))
            self.assertEqual(source.bytes, 8)
            self.assertEqual(cache.saved_bytes, 8)
            path, _ = next(iter(cache.entries.values()))
            with open(path, "wb") as f:
                f.write(b"xxxxxxxx")
            self.assertEqual(first, cache.get_range("a", 0, 8))
            self.assertEqual(source.bytes, 16)
            cache.close()

    def test_budget(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 8, reserve=0)
            for offset in (0, 8, 0):
                cache.get_range("a", offset, 8)
                self.assertLessEqual(cache.used, 8)
            self.assertEqual(source.bytes, 24)
            cache.get_range("a", 0, 9)
            self.assertLessEqual(cache.used, 8)
            cache.close()

    def test_stable_survives_expert_sweeps(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 16, reserve=0)
            stable = cache.get_range_with_priority("shared", 0, 8, stable=True)
            for step in range(5):
                cache.get_range("expert", step * 8, 8)
                self.assertEqual(stable, cache.get_range_with_priority("shared", 0, 8, stable=True))
            self.assertEqual(cache.snapshot()["saved_bytes"], 40)
            self.assertEqual(cache.snapshot()["stable_bytes"], 8)
            self.assertEqual(source.bytes, 48)
            cache.close()

    def test_fresh_bypasses_cached_data(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 16, reserve=0)
            first = cache.get_range("a", 0, 8)
            source.corrupt = True
            self.assertNotEqual(first, cache.get_range_fresh("a", 0, 8))
            self.assertEqual(first, cache.get_range("a", 0, 8))
            self.assertEqual(source.resolves, 1)
            self.assertEqual(source.bytes, 16)
            cache.close()

    def test_disk_headroom_and_io_failure(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 16, reserve=0)
            with patch("q480.range_cache.tempfile.NamedTemporaryFile", side_effect=OSError("disk full")):
                self.assertEqual(cache.get_range("a", 0, 8), bytearray(range(8)))
            self.assertTrue(cache.disabled)
            self.assertEqual(cache.used, 0)
            self.assertEqual(cache.get_range("a", 0, 8), bytearray(range(8)))
            cache.close()

    def test_concurrent_requests_remain_bounded(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 32, reserve=0)
            with ThreadPoolExecutor(max_workers=4) as pool:
                values = list(pool.map(lambda offset: cache.get_range("x", offset, 8), range(16)))
            self.assertEqual(values, [bytearray(range(i, i + 8)) for i in range(16)])
            self.assertLessEqual(cache.used, 32)
            cache.close()
            with self.assertRaises(RuntimeError):
                cache.get_range("a", 0, 8)

    def test_mutation_and_short_read(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 16, reserve=0)
            with patch.object(source, "get_range", return_value=bytearray(1)):
                with self.assertRaises(IOError):
                    cache.get_range("a", 0, 8)
            self.assertEqual(cache.used, 0)
            source.revision = "b" * 40
            with self.assertRaises(ValueError):
                cache.get_range("a", 0, 8)
            cache.close()

    def test_shared_only_disjoint_expert_trace(self):
        # Scaled from real layer 31: 329 MB shared, 8 x 94 MB experts,
        # no overlapping selected experts between the two hidden inputs.
        results = {}
        for admission in ("all", "shared-only", "repeat"):
            with tempfile.TemporaryDirectory() as d:
                source = Source()
                cache = RangeCache(source, d, 1610, reserve=0, admission=admission)
                for offset in (0, 8):
                    self.assertEqual(cache.get_range_with_priority("shared", 0, 329, stable=True),
                                     bytearray(i % 251 for i in range(329)))
                    for expert in range(offset, offset + 8):
                        self.assertEqual(cache.get_range("experts", expert * 94, 94),
                                         bytearray(i % 251 for i in range(expert * 94, (expert + 1) * 94)))
                results[admission] = (source.bytes, cache.snapshot())
                cache.close()
        for admission in ("shared-only", "repeat"):
            network, metrics = results[admission]
            self.assertEqual(network, results["all"][0])
            self.assertEqual(metrics["saved_bytes"], 329)
            self.assertEqual(metrics["bytes_written"], 329)
            self.assertEqual(metrics["evictions"], 0)
            self.assertEqual(metrics["bypasses"], 16)
        self.assertEqual(results["all"][1]["bytes_written"], 1833)
        self.assertGreater(results["all"][1]["evictions"], 0)
        print("scaled disjoint trace:", results)

    def test_repeat_admits_only_after_reuse_and_bounds_history(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 32, reserve=0, admission="repeat", probation_limit=2)
            data = cache.get_range("expert", 0, 8)
            self.assertEqual(cache.used, 0)
            self.assertEqual(cache.get_range("expert", 0, 8), data)
            self.assertEqual(cache.used, 8)
            self.assertEqual(cache.get_range("expert", 0, 8), data)
            self.assertEqual(cache.hits, 1)
            for offset in (8, 16, 24):
                cache.get_range("expert", offset, 8)
            self.assertLessEqual(cache.snapshot()["probation_entries"], 2)
            cache.close()

    def test_shared_ram_is_immutable_bounded_and_refetches_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 0, reserve=0, admission="shared-only", ram_budget=16)
            expected = bytearray(range(8))
            first = cache.get_range_with_priority("a", 0, 8, stable=True)
            first[0] = 99
            self.assertEqual(cache.get_range_with_priority("a", 0, 8, stable=True), expected)
            self.assertEqual(cache.get_range_fresh("a", 0, 8), expected)
            self.assertEqual(source.bytes, 16)
            key = ("a", 0, 8)
            _, digest = cache.ram_entries[key]
            cache.ram_entries[key] = (b"xxxxxxxx", digest)
            self.assertEqual(cache.get_range_with_priority("a", 0, 8, stable=True), expected)
            self.assertEqual(cache.corruptions, 1)
            for offset in (8, 16, 24):
                cache.get_range_with_priority("a", offset, 8, stable=True)
            self.assertEqual(cache.ram_used, 16)
            self.assertEqual(cache.ram_hits, 1)
            self.assertEqual(cache.bytes_written, 0)
            cache.get_range("expert", 0, 8)
            self.assertNotIn(("expert", 0, 8), cache.ram_entries)
            cache.close()
            self.assertEqual(cache.ram_used, 0)

    def test_shared_ram_overflow_can_use_disk(self):
        with tempfile.TemporaryDirectory() as d:
            cache = RangeCache(Source(), d, 16, reserve=0, admission="shared-only", ram_budget=8)
            cache.get_range_with_priority("shared", 0, 8, stable=True)
            cache.get_range_with_priority("shared", 8, 8, stable=True)
            self.assertEqual(cache.ram_used, 8)
            self.assertEqual(cache.used, 8)
            self.assertEqual(cache.bytes_written, 8)
            cache.close()

    def test_revision(self):
        source = Source()
        source.revision = "main"
        with self.assertRaises(ValueError):
            RangeCache(source, None, 8)

if __name__ == "__main__":
    unittest.main()
