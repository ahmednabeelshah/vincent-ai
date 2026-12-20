"""CPU-only real TensorStore + tiny public synthetic Qwen model parity."""
import json
import os
import tempfile
import unittest

import torch

from q480.engine import Cfg, StreamingModel
from q480.range_cache import RangeCache
from q480.rangeio import RangeClient, TensorStore
from q480.tinyfix import TINY, build_tiny, serve


class CacheIntegration(unittest.TestCase):
    def test_streamed_logits_and_fresh_integrity(self):
        self.check_mode("all")

    def test_shared_only_logits_and_fresh_integrity(self):
        self.check_mode("shared-only")

    def test_repeat_logits_and_fresh_integrity(self):
        self.check_mode("repeat")

    def test_shared_ram_logits_and_fresh_integrity(self):
        self.check_mode("shared-only", disk_budget=0, ram_budget=1 << 20)

    def check_mode(self, admission, disk_budget=1 << 20, ram_budget=0):
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            model = build_tiny(d, seed=27, shard="20KB")
            with open(os.path.join(d, "model.safetensors.index.json")) as f:
                wm = json.load(f)["weight_map"]
            srv, base, handler = serve(d)
            clients = [RangeClient(base, "tiny/test", "a" * 40) for _ in range(2)]
            cache = RangeCache(clients[1], d, disk_budget, reserve=0, admission=admission, ram_budget=ram_budget)
            stores = [TensorStore(c, wm, cache_bytes=1 << 20, workers=4) for c in [clients[0], cache]]
            try:
                engines = [StreamingModel(Cfg(TINY), s, window=2) for s in stores]
                kvs = [[{} for _ in range(TINY["num_hidden_layers"])] for _ in engines]
                ids, pos = [4, 9, 12], 0
                for step in range(4):
                    logits = [e.forward(ids, k, pos)[0] for e, k in zip(engines, kvs)]
                    self.assertTrue(torch.equal(*logits))
                    if step == 0:
                        official = model(torch.tensor([ids]), use_cache=False).logits[:, -1:, :]
                        self.assertTrue(torch.equal(official, logits[0]))
                    pos += len(ids)
                    ids = [int(logits[0].argmax())]
                self.assertGreater(cache.saved_bytes, 0)
                if ram_budget:
                    self.assertGreater(cache.ram_hits, 0)
                    self.assertEqual(cache.bytes_written, 0)
                    self.assertLessEqual(cache.ram_used, ram_budget)
                self.assertLess(clients[1].acct.snapshot()["bytes"], clients[0].acct.snapshot()["bytes"])
                for a, b in zip(*kvs):
                    self.assertTrue(torch.equal(a["k"], b["k"]))
                    self.assertTrue(torch.equal(a["v"], b["v"]))
                # Same exact tensor already cached. An independent second transport
                # read must detect server corruption rather than re-read cache.
                name = "model.norm.weight"
                st = stores[1]
                st.drop([name])
                st.verify_double = True
                shard, start, length, _ = st.tensor_span(name)
                cache.get_range_with_priority(shard, start, length, stable=True)
                handler.corrupt = staticmethod(lambda f, a, b: f == shard and a == start and b == start + length - 1)
                with self.assertRaisesRegex(IOError, "double-fetch mismatch"):
                    st.get(name)
                self.assertGreater(cache.fresh_reads, 0)
                print("tiny uncached network bytes", clients[0].acct.snapshot()["bytes"],
                      "cached network bytes", clients[1].acct.snapshot()["bytes"],
                      "cache", cache.snapshot())
            finally:
                handler.corrupt = None
                for st in stores:
                    st.pool.shutdown(wait=True)
                cache.close()
                srv.shutdown()
                srv.server_close()


if __name__ == "__main__":
    unittest.main()
