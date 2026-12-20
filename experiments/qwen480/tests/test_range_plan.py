"""Network-byte contracts for stable expert ranges; no real-weight reads."""
import tempfile
import unittest

from q480.range_plan import stable_groups
from q480.tiered_cache import TieredRangeCache

def items(experts):
    return [(f"model.layers.0.mlp.experts.{e}.{p}_proj.weight", e*12+i*4, 4, {})
            for e in experts for i,p in enumerate(("gate","up","down"))]

class Source:
    revision="a"*40
    repo="fixture"
    base="fixture"
    def __init__(self): self.bytes=0; self.calls=0
    def get_range(self, name, start, length):
        self.bytes += length
        self.calls += 1
        return bytearray((i%251 for i in range(start,start+length)))

def fetch(cache, groups):
    out={}
    for group in groups:
        lo=group[0][1]; hi=group[-1][1]+group[-1][2]
        data=cache.get_range_with_priority("shard",lo,hi-lo,stable=False)
        for name,start,length,_ in group:
            out[name]=bytes(data[start-lo:start-lo+length])
    return out

class RangePlanTests(unittest.TestCase):
    def test_route_change_reuses_exact_expert_bytes(self):
        trace=[items([0,1]),items([1])]
        results={}
        for mode in ("legacy","stable"):
            with tempfile.TemporaryDirectory() as d:
                source=Source()
                cache=TieredRangeCache(source,d,shared_bytes=0,expert_bytes=64,expert_min_bytes=1,reserve=0)
                try:
                    output=[fetch(cache,stable_groups(spans) if mode=="stable" else [spans]) for spans in trace]
                    results[mode]=(source.bytes,source.calls,output,cache.snapshot())
                finally:
                    cache.close()
        self.assertEqual(results["legacy"][2],results["stable"][2])
        self.assertEqual(results["legacy"][0],36)
        self.assertEqual(results["stable"][0],24)
        self.assertEqual(results["stable"][3]["experts"]["saved_bytes"],12)
        # This trace is explicitly synthetic; no actual-model speed claim.
        print("fixture source bytes legacy=36 stable=24; exact selected bytes preserved")
    def test_expert_gaps_never_read_unselected_bytes(self):
        a=items([0])
        a[1]=(a[1][0],6,2,{})
        self.assertEqual([len(g) for g in stable_groups(a)],[1,2])
    def test_different_experts_or_shared_never_mix(self):
        a=items([0,1])+[("model.layers.0.self_attn.q_proj.weight",24,4,{})]
        groups=list(stable_groups(a))
        self.assertEqual([len(g) for g in groups],[3,3,1])
        self.assertEqual([x for g in groups for x in g],a)
    def test_shared_coalescing_retained(self):
        a=[("model.norm.weight",0,4,{}),("lm_head.weight",6,4,{})]
        self.assertEqual(len(list(stable_groups(a))),1)
        self.assertEqual(len(list(stable_groups(a,shared_gap=2))),2)
    def test_overlap_rejected(self):
        a=items([0])
        a[1]=(a[1][0],2,4,{})
        with self.assertRaises(ValueError):
            list(stable_groups(a))

if __name__ == "__main__":
    unittest.main()
