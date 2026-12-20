import concurrent.futures
import threading
import time
import unittest
from q480.resolution_cache import ResolutionCache


class TestResolutionCache(unittest.TestCase):
    def test_concurrent_same_shard_one_resolution(self):
        c = ResolutionCache()
        entered, release = threading.Event(), threading.Event()
        calls = []
        def resolve(name):
            calls.append(name)
            entered.set()
            if not release.wait(5): raise RuntimeError("test deadline")
            return {"expires": time.time()+60, "size": 128, "revision": "a"*40}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            a = pool.submit(c.lookup, "s", resolve)
            self.assertTrue(entered.wait(2))
            b = pool.submit(c.lookup, "s", resolve, force=True)
            deadline = time.monotonic()+2
            while c.snapshot()["coalesced_resolutions"] < 1 and time.monotonic() < deadline:
                time.sleep(.005)
            release.set()
            self.assertEqual(a.result(), b.result())
        self.assertEqual(calls, ["s"])
        self.assertEqual(c.snapshot(), {"coalesced_resolutions":1,"pending_resolutions":0})
    def test_distinct_shards_can_resolve_in_parallel(self):
        c = ResolutionCache()
        barrier = threading.Barrier(2)
        def resolve(name):
            barrier.wait(timeout=3)
            return {"expires":time.time()+60,"name":name}
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            a=pool.submit(c.lookup,"a",resolve)
            b=pool.submit(c.lookup,"b",resolve)
            self.assertEqual(a.result()["name"],"a")
            self.assertEqual(b.result()["name"],"b")
    def test_expiry_and_force_refresh(self):
        now = [0]
        c = ResolutionCache(clock=lambda:now[0])
        calls=[]
        def resolve(name):
            calls.append(name)
            return {"expires": now[0]+10,"record":len(calls)}
        self.assertEqual(c.lookup("s",resolve)["record"],1)
        self.assertEqual(c.lookup("s",resolve)["record"],1)
        self.assertEqual(c.lookup("s",resolve,force=True)["record"],2)
        now[0]=11
        self.assertEqual(c.lookup("s",resolve)["record"],3)
    def test_failure_is_not_cached_and_old_url_not_reused(self):
        c=ResolutionCache()
        good=lambda n:{"expires":time.time()+60,"source":"verified"}
        c.lookup("s",good)
        def bad(name): raise IOError("verification failed")
        with self.assertRaises(IOError): c.lookup("s",bad,force=True)
        self.assertEqual(c.snapshot()["pending_resolutions"],0)
        with self.assertRaises(IOError): c.lookup("s",bad)
        self.assertEqual(c.lookup("s",good)["source"],"verified")


if __name__=="__main__":
    unittest.main()
