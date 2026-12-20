"""CPU-only real TensorStore + tiny public synthetic Qwen model parity."""
import copy
import json
import os
import tempfile
import unittest

import torch

from q480.engine import Cfg, StreamingModel
from q480.range_cache import RangeCache
from q480.speculative import decode_block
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


    def test_tiered_route_stable_exact_official_forward(self):
        from q480.tiered_cache import TieredRangeCache
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            model=build_tiny(d,seed=27,shard="20KB")
            with open(os.path.join(d,"model.safetensors.index.json")) as f:
                wm=json.load(f)["weight_map"]
            srv,base,_=serve(d)
            client=RangeClient(base,"tiny/test","a"*40)
            cache=TieredRangeCache(client,d,shared_bytes=1<<20,expert_bytes=1<<20,
                                   expert_min_bytes=1,reserve=0)
            store=TensorStore(cache,wm,cache_bytes=0,workers=4)
            baseline=TensorStore(RangeClient(base,"tiny/test","a"*40),wm,cache_bytes=0,workers=4)
            try:
                engine=StreamingModel(Cfg(TINY),store,window=2)
                uncached=StreamingModel(Cfg(TINY),baseline,window=2)
                kvs=[{} for _ in range(TINY["num_hidden_layers"])]
                ref_kvs=[{} for _ in kvs]
                ids=[4,9,12]
                pos=0
                for step in range(3):
                    logits,layers=engine.forward(ids,kvs,pos)
                    ref,_=uncached.forward(ids,ref_kvs,pos)
                    self.assertTrue(torch.equal(ref,logits))
                    if step==0:
                        official=model(torch.tensor([ids]),use_cache=False).logits[:,-1:,:]
                        self.assertTrue(torch.equal(official,logits))
                    self.assertEqual(layers,TINY["num_hidden_layers"])
                    pos+=len(ids)
                    ids=[int(logits[0].argmax())]
                for left,right in zip(kvs,ref_kvs):
                    self.assertTrue(torch.equal(left["k"],right["k"]))
                    self.assertTrue(torch.equal(left["v"],right["v"]))
                self.assertGreater(cache.snapshot()["shared"]["saved_bytes"],0)
                self.assertFalse(store.pending)
            finally:
                store.pool.shutdown(wait=True)
                baseline.pool.shutdown(wait=True)
                cache.close()
                srv.shutdown()
                srv.server_close()

    def test_speculative_block_matches_serial_with_async_tensorstore_prefetch(self):
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            model = build_tiny(d, seed=44, shard="20KB")
            with open(os.path.join(d, "model.safetensors.index.json")) as f:
                weight_map = json.load(f)["weight_map"]
            server, base, _ = serve(d)
            clients = [
                RangeClient(base, "tiny/test", "a" * 40, timeout=20)
                for _ in range(2)
            ]
            stores = [
                TensorStore(client, weight_map, cache_bytes=0, workers=4)
                for client in clients
            ]
            try:
                engines = [
                    StreamingModel(Cfg(TINY), store, window=2)
                    for store in stores
                ]
                prefix_ids = [4, 9, 12]
                prefix_kvs = [
                    [{} for _ in range(TINY["num_hidden_layers"])]
                    for _ in engines
                ]
                prefix_logits = [
                    engine.forward(prefix_ids, kv, 0)[0]
                    for engine, kv in zip(engines, prefix_kvs)
                ]
                self.assertTrue(torch.equal(*prefix_logits))

                # Distinct synthetic token IDs force the model to derive the
                # expert union from real router outputs, not a scripted list.
                block_ids = [17, 23, 41, 7, 52, 11, 65, 14]
                serial_kv = copy.deepcopy(prefix_kvs[0])
                serial_logits = []
                for offset, token in enumerate(block_ids):
                    logits, _ = engines[0].forward(
                        [token], serial_kv, len(prefix_ids) + offset
                    )
                    serial_logits.append(logits)

                caller_prefix = copy.deepcopy(prefix_kvs[1])
                block_logits, block_kv = decode_block(
                    engines[1], block_ids, prefix_kvs[1], len(prefix_ids)
                )
                self.assertTrue(torch.equal(
                    torch.cat(serial_logits, dim=1),
                    torch.cat(block_logits, dim=1),
                ))
                for left, right in zip(serial_kv, block_kv):
                    self.assertTrue(torch.equal(left["k"], right["k"]))
                    self.assertTrue(torch.equal(left["v"], right["v"]))
                for left, right in zip(prefix_kvs[1], caller_prefix):
                    if left["k"] is None:
                        self.assertIsNone(right["k"])
                    else:
                        self.assertTrue(torch.equal(left["k"], right["k"]))
                    if left["v"] is None:
                        self.assertIsNone(right["v"])
                    else:
                        self.assertTrue(torch.equal(left["v"], right["v"]))
                self.assertFalse(any(store.pending for store in stores))
                print(
                    "tiny TensorStore speculative block: exact serial logits/KV; "
                    "thread-pool prefetch futures resolved; pending=0"
                )
            finally:
                for store in stores:
                    store.pool.shutdown(wait=True)
                server.shutdown()
                server.server_close()

if __name__ == "__main__":
    unittest.main()
