"""Network-free full release transport and admission regression."""
from datetime import datetime,timezone,timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from bridge import checkpoint_custody as c
from bridge.github_full_release import FullReleaseStore,manifest,validate,transfer_plan,checked_admission
from bridge.test_github_journal import FixtureStore,generation

class FullFixture(FullReleaseStore,FixtureStore):
    def __init__(self):
        FixtureStore.__init__(self)
        self.storage=1024**2
        self.admission={"storage_reserve_bytes":512*1024,"transfer_reserve_bytes":1024,
                        "remaining_scratch_bytes":1024**2}
    def _lease(self):
        pass  # explicit test-only synthetic principal; no actual network

class FullReleaseTests(unittest.TestCase):
    def test_317_shard_actual_size_metadata_only(self):
        total=7_409_492_036
        n=317;part=(total-1088)//n
        files=[{"name":f"part-{i:04d}.safetensors","size":part+(total-1088-part*n if i==n-1 else 0),
                "sha256":c.sha(str(i).encode())} for i in range(n)]
        files.extend([{"name":"manifest.json","size":1024,"sha256":"a"*64},
                      {"name":"COMPLETE","size":64,"sha256":"b"*64}])
        doc={"version":2,"kind":"full-native-release","binding":"a"*64,"parent":c.PARENT,
             "source":"b"*40,"step":1,"previous":None,"files":files}
        plan=transfer_plan(doc)
        self.assertEqual(plan["asset_count"],320)
        self.assertEqual(plan["restore_scratch_bytes"],total)
        self.assertGreaterEqual(plan["required_transfer_bytes"],3*total)
        self.assertGreater(2*plan["release_binary_bytes"],10_000_000_000)
        # No increase in legacy v1 cap.
        legacy={"version":1,"kind":"journal","parent":c.PARENT,"source":"b"*40,"step":1,
                "files":files,"assembled_sha256":None}
        with self.assertRaisesRegex(ValueError,"file count"):
            c.validate(legacy)

    def test_publish_independent_restore_without_source(self):
        f=FullFixture()
        with TemporaryDirectory() as d:
            root=Path(d);p=generation(root/"source",f.binding)
            doc=manifest(p,binding=f.binding,source=f.source,previous=None)
            checked=[]
            verify=lambda p: checked.append(c.sha((p/"manifest.json").read_bytes()))
            got=f.publish_and_restore(p,doc,root/"restore",verify)
            self.assertTrue(got["byte_exact_verified"])
            self.assertFalse(got["native_next_update_verified"])
            self.assertTrue(f.rel["immutable"])
            count=f.uploads
            # Drop local source, recover solely from pinned release.
            import shutil
            shutil.rmtree(p)
            new=f.restore_pinned(doc,root/"restart",verify)
            self.assertEqual(new["identity"],got["identity"])
            self.assertEqual(f.uploads,count)
            self.assertEqual(len(checked),2)
            self.assertEqual(checked[0],checked[1])
            with self.assertRaisesRegex(ValueError,"pinned"):
                f.restore_latest(None,None)

    def test_capacity_insufficient_before_any_provider_write(self):
        f=FullFixture();f.remaining=1024
        with TemporaryDirectory() as d:
            root=Path(d);p=generation(root/"source",f.binding)
            doc=manifest(p,binding=f.binding,source=f.source,previous=None)
            with self.assertRaisesRegex(ValueError,"reserve"):
                f.publish_and_restore(p,doc,root/"restore",lambda _:None)
            self.assertEqual(f.uploads,0)
            self.assertEqual(f.releases,[])

    def test_corrupt_published_asset_no_restore(self):
        f=FullFixture()
        with TemporaryDirectory() as d:
            root=Path(d);p=generation(root/"source",f.binding)
            doc=manifest(p,binding=f.binding,source=f.source,previous=None)
            f.publish_and_restore(p,doc,root/"restore",lambda _:None)
            f.payloads[f.assets["part-0000.safetensors"]["id"]]=b"bad"
            with self.assertRaisesRegex(ValueError,"byte mismatch"):
                f.restore_pinned(doc,root/"restart",lambda _:None)
            self.assertEqual(list((root/"restart").iterdir()),[])

    def test_independent_admission_pin_and_public_denial(self):
        now=datetime.now(timezone.utc)
        a={"repository_id":1498863129,"lease_id":"fixture-lease-12345","issued_utc":now.isoformat(),
           "expires_utc":(now+timedelta(minutes=10)).isoformat(),
           "private_acl_verified":True,"credential_scope_verified":True,"zero_incremental_cost_verified":True,
           "provider_hard_no_paid_verified":True,"immutable_releases_verified":True,"single_writer_verified":True,
           "remaining_storage_bytes":2**34,"storage_reserve_bytes":2**33,"remaining_transfer_bytes":2**35,
           "transfer_reserve_bytes":2**30,"remaining_scratch_bytes":2**33,"evidence":"synthetic test only"}
        pin=c.sha(c.encoded(a))
        self.assertEqual(checked_admission(a,pin,now),a)
        with self.assertRaisesRegex(ValueError,"digest"):
            checked_admission(dict(a,remaining_storage_bytes=1),pin,now)
        with self.assertRaisesRegex(ValueError,"stale"):
            checked_admission(a,pin,now+timedelta(hours=1))
        with patch.dict("os.environ",{"GITHUB_ACTIONS":"true"}):
            with self.assertRaisesRegex(ValueError,"public runner"):
                FullReleaseStore("a"*64,"b"*40,a,pin,lambda *_:self.fail("credential accessed"),lambda _:True)

if __name__=="__main__":
    unittest.main()
