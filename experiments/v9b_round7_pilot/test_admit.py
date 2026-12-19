import unittest,hashlib,copy
from .admit import grant_checks,PARENT_ID,RECOVERY_SOURCE
from .round8_adapter import verify_adapter
class Test(unittest.TestCase):
    def test_no_grant(self):
        with self.assertRaises(ValueError):grant_checks({},"a"*64,"audit",100)
    def test_audit_grant_expiry(self):
        g=dict(approval_type="owner-databricks-secret-acl-v1",kind="audit",entry_sha256="a"*64,source="b"*40,issued=90,expires=110)
        for k in ("free_only_verified","owner_reviewed","private_acl_verified","single_writer_verified","both_registries_idle_at_admission","ci_verified"):g[k]=True
        self.assertTrue(grant_checks(g,"a"*64,"audit",100))
        with self.assertRaises(ValueError):grant_checks(g,"a"*64,"audit",110)
        with self.assertRaises(ValueError):grant_checks(g,"c"*64,"audit",100)
        g["kind"]="pilot"
        with self.assertRaises((KeyError,ValueError)):grant_checks(g,"a"*64,"pilot",100)
    def test_adapter_held(self):self.assertFalse(verify_adapter({"exact_adapter_verified":True},None))
