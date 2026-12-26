"""Synthetic geometry, byte-efficiency and resume regression tests."""
import struct
import tempfile
import unittest
from pathlib import Path
from test_four_source_streaming import MODULES, REPO, SHARD
from test_four_source_migration import _make_remote_safetensors, _build_mock_fetcher
import json

class ShapeEfficiencyTests(unittest.TestCase):
    def test_deepseek_projection_candidates_and_whole_slot_plan(self):
        for m in MODULES[:2]:
            ds = next(r for r in m.APPROVED_SOURCES if r.startswith("deepseek-ai/"))
            alt = next(r for r in m.APPROVED_SOURCES if r != ds)
            w = "layers.0.attn.wo_b.weight"
            n = "layers.0.attn_norm.weight"
            indices = {r: {} for r in m.APPROVED_SOURCES}
            indices[ds] = indices[alt] = {w: SHARD, n: SHARD}
            class Fake:
                def resolve_remote_shape_dtype(self, repo, rev, key):
                    return (([256, 5120] if repo == ds else [256, 6144]) if key == w else [6144]), "BF16"
                def extract_slice(self,*a,**k):
                    raise AssertionError("No payload during planning")
            a=m.DisjointSliceAllocator()
            targets=[{"key":"weight","member":"weight","shape":[128,6144]}, {"key":"norm","member":"norm","shape":[6144]}]
            self.assertIn(w, m._candidate_keys(indices[ds], is_1d_norm=False, prefer_layer=0))
            repo,rev,trial,plan=m._plan_verified_slot(Fake(),indices,a,targets,ds,{},0)
            self.assertEqual(repo,alt)
            self.assertEqual(len(plan),2)
            self.assertEqual(a.to_dict(),m.DisjointSliceAllocator().to_dict())
            with self.assertRaisesRegex(ValueError,"No fully compatible"):
                m._plan_verified_slot(Fake(),indices,a,targets,ds,{"weight":(w,0,128)},0)

    def test_selective_rect_and_durable_header(self):
        for m in MODULES[:2]:
            rev=m.APPROVED_SOURCES[REPO]
            key="layers.0.attn.wo_b.weight"
            raw=_make_remote_safetensors({key:([4,16],"F32",struct.pack("<64f",*range(64)))})
            f=_build_mock_fetcher({(REPO,rev):{"model.safetensors.index.json":json.dumps({"weight_map":{key:SHARD}}).encode(),SHARD:raw}})
            with tempfile.TemporaryDirectory() as td:
                x=m.StrictHFExtractor(budget_bytes=10000,cache_dir=Path(td),fetcher=f)
                x.fetch_index(REPO,rev); x.fetch_header(REPO,rev,SHARD)
                before=x.used_bytes
                vals,shape,*_=x.extract_slice(REPO,rev,key,row_start=1,row_count=2,col_start=5,col_count=4)
                self.assertEqual(shape,[2,4]); self.assertEqual(vals,[21,22,23,24,37,38,39,40])
                self.assertEqual(x.used_bytes-before,32)
                y=m.StrictHFExtractor(budget_bytes=10000,cache_dir=Path(td),fetcher=f)
                y.fetch_header(REPO,rev,SHARD)
                self.assertEqual(y.used_bytes,0)
                p=next(Path(td).glob("*.header_v1"))
                b=p.read_bytes(); p.write_bytes(b[:-1]+bytes([b[-1]^1]))
                z=m.StrictHFExtractor(budget_bytes=10000,cache_dir=Path(td),fetcher=f)
                with self.assertRaisesRegex(ValueError,"SHA-256 mismatch"):
                    z.fetch_header(REPO,rev,SHARD)

    def test_fp8_column_offset_applies_correct_scale(self):
        for m in MODULES[:2]:
            rev=m.APPROVED_SOURCES[REPO]
            key="layers.0.attn.wo_b.weight"
            sk="layers.0.attn.wo_b.weight_scale_inv"
            raw=_make_remote_safetensors({key:([32,64],"F8_E4M3",bytes([0x38])*2048),sk:([1,2],"F8_E8M0",bytes([127,128]))})
            f=_build_mock_fetcher({(REPO,rev):{"model.safetensors.index.json":json.dumps({"weight_map":{key:SHARD,sk:SHARD}}).encode(),SHARD:raw}})
            x=m.StrictHFExtractor(budget_bytes=10000,fetcher=f)
            x.fetch_index(REPO,rev); x.fetch_header(REPO,rev,SHARD)
            before=x.used_bytes
            vals,shape,*_=x.extract_slice(REPO,rev,key,row_start=0,row_count=2,col_start=32,col_count=16)
            self.assertEqual(shape,[2,16]); self.assertEqual(vals,[2.0]*32)
            self.assertEqual(x.used_bytes-before,34)

if __name__ == "__main__": unittest.main()
