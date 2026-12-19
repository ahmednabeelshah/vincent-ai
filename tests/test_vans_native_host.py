"""Pure public fixtures for separate-role host admission. No actual grant."""
import copy
import unittest
from experiments.vincent_unified.autonomous_host import validate_grant,role_access,mount_type

class HostPreflight(unittest.TestCase):
    def setUp(self):
        self.now=1000
        self.g=dict(schema="vincent-private-host-preflight-1",issued_unix=900,expires_unix=1100,
            roles={n:dict(uid=1000+i,root="/srv/vincent/"+n) for i,n in enumerate(
                ("worker","verifier","data_authority","execution_authority"))},
            plan_sha256="a"*64,source_sha256="b"*64,data_review_sha256="c"*64,
            resource_review_sha256="d"*64,acl_review_sha256="e"*64,custody_review_sha256="f"*64,
            free_only_review_sha256="1"*64,snapshot_budget_bytes=2**20,threads=4,wall_seconds=120)
        self.facts={n:dict(owner=v["uid"],directory=True,canonical=True,private_mode=True,
            read=n=="worker",write=n=="worker",search=n=="worker") for n,v in self.g["roles"].items()}
    def test_role_boundaries(self):
        validate_grant(self.g,self.now)
        role_access(self.g["roles"],1000,self.facts)
        self.facts["verifier"]["read"]=True
        with self.assertRaisesRegex(ValueError,"accessible"):role_access(self.g["roles"],1000,self.facts)
    def test_no_self_approval_or_expired_grant(self):
        for mutation in ("uid","pin","expiry","nested"):
            g=copy.deepcopy(self.g)
            if mutation=="uid":g["roles"]["verifier"]["uid"]=1000
            if mutation=="pin":g["data_review_sha256"]=None
            if mutation=="expiry":g["expires_unix"]=1000
            if mutation=="nested":g["roles"]["verifier"]["root"]="/srv/vincent/worker/verifier"
            with self.assertRaises(ValueError):validate_grant(g,self.now)
    def test_mount_classification(self):
        mi="1 0 1:2 / / rw - ext4 /dev/x rw\n2 1 0:4 / /tmp rw - tmpfs tmpfs rw\n3 1 0:5 / /mnt/my\\040disk rw - fuse.s3 fuse rw"
        self.assertEqual(mount_type("/srv/vincent/worker",mi),"ext4")
        self.assertEqual(mount_type("/tmp/worker",mi),"tmpfs")
        self.assertEqual(mount_type("/mnt/my disk/worker",mi),"fuse.s3")
