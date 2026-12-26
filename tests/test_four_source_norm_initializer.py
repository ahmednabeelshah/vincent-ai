"""Synthetic regressions for the observed 12,288-wide norm_spectral blocker."""
import json
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_four_source_streaming import MODULES, SHARD, load
import test_four_source_migration as fixture_mod

KEY="layers.1.peers.6.base.norm_weight_q"
SKEY=KEY[:-2]+"_scale"
NORM="layers.0.attn_norm.weight"

class NormInitializerTests(unittest.TestCase):
    def test_exact_source_preferred_and_anchors_never_adapted(self):
        for m in MODULES[:2]:
            preferred, other = list(m.APPROVED_SOURCES)[:2]
            indices={r:{NORM:SHARD} for r in m.APPROVED_SOURCES}
            class Fake:
                def resolve_remote_shape_dtype(self, repo, rev, key):
                    return ([12288] if repo==other else [5120]),"BF16"
            target={"key":KEY,"member":"base.norm_weight","shape":[12288],"dtype":"I8"}
            alloc=m.DisjointSliceAllocator()
            planned=m._plan_verified_slot(Fake(),indices,alloc,[target],preferred,{},0)
            self.assertEqual(planned[0],other)
            self.assertEqual(len(planned[3][0]),6)
            with self.assertRaisesRegex(ValueError,"No fully compatible"):
                m._plan_verified_slot(Fake(),indices,alloc,[target],preferred,
                    {"base.norm_weight":(NORM,None,None)},0)
            class Narrow:
                def resolve_remote_shape_dtype(self,*args): return [5120],"BF16"
            planned=m._plan_verified_slot(Narrow(),indices,alloc,[target],preferred,{},0)
            self.assertEqual(planned[3][0][6:],(m._NORM_MAPPING,(5120,)))
            self.assertEqual(alloc.to_dict(),m.DisjointSliceAllocator().to_dict())
            with self.assertRaisesRegex(ValueError,"No fully compatible"):
                m._plan_verified_slot(Narrow(),indices,alloc,[dict(target,member="base.weight")],preferred,{},0)

    def test_preserve_15_slots_and_verify_derived_candidate(self):
        fixture=fixture_mod.TestStandaloneNotebookRegression()
        for m in MODULES[:2]:
            with tempfile.TemporaryDirectory() as td:
                parent,stage,publish=(Path(td)/n for n in ("parent","stage","candidate"))
                fixture._build_27_slot_56_exp_synthetic_parent(parent)
                shard=parent/"model-00001.safetensors"
                _,hdr=m.parse_safetensors_header(shard)
                tensors={k:m.read_local_tensor(shard,k) for k in hdr if k!="__metadata__"}
                for k in ("layers.1.peers.6.base.weight_q","layers.1.peers.6.base.weight_scale"):
                    del tensors[k]
                # Parent q is already +127 everywhere, so physical change MUST
                # be established via the paired scale rather than faked q changes.
                tensors[KEY]=([12288],"I8",bytes([127])*12288)
                tensors[SKEY]=([1],"F32",struct.pack("<f",1/127))
                digest=m.write_safetensors_file(shard,tensors)
                cfg=json.loads((parent/"config.json").read_text())
                cfg["layer_peer_specs"][1][6].update(kind="norm_spectral",in_dim=12288,out_dim=12288,mid_dim=12288)
                (parent/"config.json").write_text(json.dumps(cfg))
                (parent/"model.safetensors.index.json").write_text(json.dumps({"weight_map":{k:shard.name for k in tensors}}))
                manifest=json.loads((parent/"provenance_manifest.json").read_text())
                manifest.update(shard_sha256={shard.name:digest},config_sha256=m.sha256_file(parent/"config.json"),
                                index_sha256=m.sha256_file(parent/"model.safetensors.index.json"))
                psha=m.atomic_write_json(parent/"provenance_manifest.json",manifest)
                files=fixture._build_large_mock_hf_repos()
                norm_shard="model-00002-of-00002.safetensors"
                for entry in files.values():
                    idx=json.loads(entry["model.safetensors.index.json"])
                    idx["weight_map"][NORM]=norm_shard
                    entry["model.safetensors.index.json"]=json.dumps(idx).encode()
                    entry[norm_shard]=fixture_mod._make_remote_safetensors({NORM:([4],"F32",struct.pack("<4f",1,2,3,4))})
                args=dict(parent_dir=parent,stage_dir=stage,publish_dir=publish,expected_parent_sha=psha,
                          strict_counts=False,fetcher=fixture_mod._build_mock_fetcher(files))
                with patch.object(m,"_norm_initializer_allowed",return_value=False):
                    first=m.run_migration(mode="extract_only",max_slots=16,**args)
                self.assertEqual(len(first["overlays"]),15)
                self.assertEqual(len(first["errors"]),1)
                old={p.name:p.read_bytes() for p in stage.glob("overlay*")}
                second=m.run_migration(mode="extract_only",**args)
                self.assertEqual(second["status"],"STAGE_COMPLETE_READY_TO_PUBLISH")
                self.assertEqual(second["derived_norm_coefficients"],12288)
                for name,blob in old.items(): self.assertEqual((stage/name).read_bytes(),blob)
                tr=next(r["tensor_records"][KEY] for r in second["slot_receipts"] if KEY in r.get("tensor_records",{}))
                self.assertEqual(tr["mapping_method"],m._NORM_MAPPING)
                self.assertEqual(tr["source_shape"],[4])
                self.assertEqual(tr["old_sha256"],tr["new_sha256"])
                pub=m.run_migration(mode="publish_only",**args)
                self.assertEqual(pub["derived_norm_coefficients"],12288)
                # Independent benchmark recognizes pair-only replacement.
                bench=load("cpu_four_source_native_benchmark_v1")
                report=bench.run_benchmark(parent_dir=parent,candidate_dir=publish,expected_parent_sha=psha,strict_counts=False)
                self.assertEqual(report["derived_norm_coefficients"],12288)
                self.assertFalse(report["intelligence_improvement_claimed"])
                q=m.read_local_tensor(publish/shard.name,KEY)[2]
                scale=m.read_local_tensor(publish/shard.name,SKEY)[2]
                m._verify_norm_initializer(KEY,tr,q,scale)
                with self.assertRaisesRegex(ValueError,"reconstruction"):
                    m._verify_norm_initializer(KEY,tr,q,struct.pack("<f",1.0))
                with self.assertRaisesRegex(ValueError,"digest"):
                    m._verify_norm_initializer(KEY,dict(tr,source_norm_raw_hex="00"*16),q,scale)

if __name__=="__main__": unittest.main()
