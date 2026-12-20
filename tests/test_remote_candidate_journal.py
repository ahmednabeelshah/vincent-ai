import hashlib
import unittest
from experiments.vincent_unified.remote_candidate_journal import RemoteCandidateJournal
from experiments.vincent_unified.v31_custody import RemoteCASAdapter

class RemoteCandidateTests(unittest.TestCase):
    def setUp(self):
        self.objects={}
        self.root=None
        self.admitted=True
        self.fenced=True
        self.cas=RemoteCASAdapter("private-fixture",
             put_if_absent=lambda key,data:self.objects.setdefault(key,data),
             get_object=lambda key:self.objects[key])
        self.admission=dict(namespace="private-fixture",parent="a"*64,plan="b"*64,remaining_bytes=100000)
    def swap(self, expected, new):
        if self.root != expected: return False
        self.root=new
        return True
    def store(self, **kw):
        return RemoteCandidateJournal(self.cas,self.admission,verify_admission=lambda _:self.admitted,
             assert_lease=lambda:self.fenced,get_root=lambda:self.root,compare_and_swap=kw.get("swap",self.swap))
    def pair(self, step=1, arm=0):
        snap=("fixture"+str(step)).encode()
        j=dict(plan="b"*64,ticks=step,current=dict(arm=arm,step=step,checkpoint=dict(
            sha256=hashlib.sha256(snap).hexdigest(),bytes=len(snap),steps=step,cursor=step)), completed=[])
        return snap,j
    def test_readback_and_lineage(self):
        vault=self.store()
        a,j=self.pair()
        x=vault.publish(a,j,arm=0,expected_root=None)
        self.assertEqual(vault.restore(x["root"])[1:],(a,j))
        b,k=self.pair(2)
        y=vault.publish(b,k,arm=0,expected_root=x["root"])
        self.assertEqual(vault.restore(y["root"])[0]["previous_root"],x["root"])
        self.assertEqual(vault.restore(x["root"])[1],a)
    def test_no_write_without_external_admission(self):
        self.admitted=False
        with self.assertRaisesRegex(ValueError,"PRIVATE_FREE_ACL"):
            self.store()
        self.assertFalse(self.objects)
    def test_no_write_without_current_fence(self):
        vault=self.store()
        self.fenced=False
        a,j=self.pair()
        with self.assertRaisesRegex(ValueError,"PROVIDER_FENCE"):
            vault.publish(a,j,arm=0,expected_root=None)
        self.assertFalse(self.objects)
    def test_root_cas_failure_keeps_previous_root(self):
        vault=self.store(swap=lambda *_:False)
        a,j=self.pair()
        with self.assertRaisesRegex(ValueError,"ROOT_CAS_REJECTED"):
            vault.publish(a,j,arm=0,expected_root=None)
        self.assertIsNone(self.root)
    def test_corruption_fails_restore(self):
        vault=self.store()
        a,j=self.pair()
        x=vault.publish(a,j,arm=0,expected_root=None)
        self.objects["private-fixture/"+hashlib.sha256(a).hexdigest()]=b"corruption"
        with self.assertRaises(ValueError): vault.restore(x["root"])
    def test_repeated_cursor_rejected(self):
        vault=self.store()
        a,j=self.pair()
        x=vault.publish(a,j,arm=0,expected_root=None)
        with self.assertRaisesRegex(ValueError,"NON_ADVANCING_JOURNAL"):
            vault.publish(a,j,arm=0,expected_root=x["root"])
