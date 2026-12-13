import unittest
from vincent.neural_fusion.real_content_audit import fingerprint,compare,pick_slots

class ContentAuditTests(unittest.TestCase):
    def test_complete_payload_and_semantics(self):
        schema={"shape":[2],"dtype":"U8","bytes":2}
        self.assertNotEqual(fingerprint("a",schema,b"ab"),fingerprint("b",schema,b"ab"))
        self.assertNotEqual(fingerprint("a",schema,b"ab"),fingerprint("a",schema,b"ac"))
        with self.assertRaises(ValueError):fingerprint("a",schema,b"a")
    def test_compare_is_not_merge(self):
        schema={"shape":[2],"dtype":"U8","bytes":2}
        a={"repo":"a","tensors":{"a":{"schema":schema,"fingerprint":fingerprint("a",schema,b"ab")}}}
        b={**a,"repo":"b"}
        r=compare(a,b)
        self.assertEqual(r["exact_equal"],["a"])
        self.assertEqual(r["equal_payload_bytes"],2)
        self.assertFalse(r["merge_approved"])
    def test_shared_slots_only(self):
        a={"index":{"layers.1.norm.weight":"x","layers.2.norm.weight":"x"}}
        b={"index":{"layers.2.norm.weight":"y"}}
        self.assertEqual(pick_slots([a,b]),["layers.2.norm.weight"])
if __name__=="__main__":unittest.main()
