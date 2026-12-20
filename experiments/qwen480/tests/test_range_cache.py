import tempfile
import unittest
from q480.range_cache import RangeCache

class Source:
    revision = "a" * 40
    def __init__(self):
        self.bytes = 0
    def get_range(self, name, start, length):
        self.bytes += length
        return bytearray((i % 251 for i in range(start, start + length)))

class Tests(unittest.TestCase):
    def test_repeat_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = RangeCache(source, d, 16)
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
            cache = RangeCache(source, d, 8)
            for offset in (0, 8, 0):
                cache.get_range("a", offset, 8)
                self.assertLessEqual(cache.used, 8)
            self.assertEqual(source.bytes, 24)
            cache.get_range("a", 0, 9)
            self.assertLessEqual(cache.used, 8)
            cache.close()

    def test_revision(self):
        source = Source()
        source.revision = "main"
        with self.assertRaises(ValueError):
            RangeCache(source, None, 8)

if __name__ == "__main__":
    unittest.main()
