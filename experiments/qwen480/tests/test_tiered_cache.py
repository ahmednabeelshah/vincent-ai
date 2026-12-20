import concurrent.futures
import tempfile
import threading
import time
import unittest
from q480.tiered_cache import TieredRangeCache

class Source:
    revision = "a"*40
    repo = "fixture"
    base = "fixture"
    def __init__(self):
        self.calls = 0
        self.lock = threading.Lock()
        self.entered = threading.Event()
        self.release = threading.Event()
        self.block = False
    def get_range(self, fname, start, length):
        with self.lock:
            self.calls += 1
        if self.block:
            self.entered.set()
            if not self.release.wait(5):
                raise RuntimeError("test deadline")
        return bytearray((start+i)%256 for i in range(length))
    def resolve(self, *args, **kwargs):
        return {}

class TieredCacheTests(unittest.TestCase):
    def test_expert_partition_keeps_early_sweep(self):
        with tempfile.TemporaryDirectory() as d:
            source = Source()
            cache = TieredRangeCache(source, d, shared_bytes=16, expert_bytes=16,
                                     expert_min_bytes=4, reserve=0)
            try:
                a = cache.get_range_with_priority("s", 0, 8, stable=True)
                x = cache.get_range("s", 80, 8)
                cache.get_range("s", 88, 8)
                cache.get_range("s", 96, 8)
                self.assertEqual(source.calls, 4)
                self.assertEqual(cache.get_range("s",80,8), x)
                self.assertEqual(cache.get_range_with_priority("s",0,8,stable=True),a)
                self.assertEqual(source.calls,4)
                self.assertEqual(cache.snapshot()["experts"]["saved_bytes"],8)
                self.assertEqual(cache.snapshot()["experts"]["used"],16)
            finally:
                cache.close()

    def test_concurrent_exact_dedup_and_no_mutability_alias(self):
        with tempfile.TemporaryDirectory() as d:
            source=Source()
            source.block=True
            cache=TieredRangeCache(source,d,shared_bytes=0,expert_bytes=0,reserve=0)
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    a=pool.submit(cache.get_range,"s",0,8)
                    self.assertTrue(source.entered.wait(2))
                    b=pool.submit(cache.get_range,"s",0,8)
                    deadline=time.monotonic()+2
                    while cache.snapshot()["coalesced_requests"]<1 and time.monotonic()<deadline:
                        time.sleep(.005)
                    source.release.set()
                    x,y=a.result(),b.result()
                self.assertEqual(source.calls,1)
                self.assertEqual(x,y)
                x[0]=255
                self.assertEqual(y[0],0)
                self.assertEqual(cache.snapshot()["inflight"],0)
                self.assertEqual(cache.snapshot()["coalesced_bytes"],8)
            finally:
                source.release.set()
                cache.close()

    def test_fresh_bypasses_cache(self):
        with tempfile.TemporaryDirectory() as d:
            source=Source()
            cache=TieredRangeCache(source,d,shared_bytes=16,expert_bytes=16,expert_min_bytes=4,reserve=0)
            try:
                cache.get_range("s",80,8)
                cache.get_range_fresh("s",80,8)
                self.assertEqual(source.calls,2)
            finally:
                cache.close()
