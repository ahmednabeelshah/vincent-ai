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

    def test_revision(self):
        source = Source()
        source.revision = "main"
        with self.assertRaises(ValueError):
            RangeCache(source, None, 8)

if __name__ == "__main__":
    unittest.main()
