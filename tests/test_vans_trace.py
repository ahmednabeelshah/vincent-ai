import unittest
from dataclasses import replace
from vincent.lab.trace import admit, cohort, CODEC, ARMS


class TraceTest(unittest.TestCase):
    def test_admission(self):
        rows = cohort()
        self.assertEqual(set(ARMS), set(admit(rows)))
        all_rows = [x for part in rows.values() for x in part]
        self.assertEqual(len(all_rows), len({x.semantic_key for x in all_rows}))
        for r in rows.values():
            self.assertEqual(sorted(x.sign_class for x in r).count("zero"), len(r)//3)
        rows["train"][0] = replace(rows["train"][0], answer="999999")
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            admit(rows)

    def test_no_truncation(self):
        x = cohort()["train"][0]
        with self.assertRaises((ValueError, AssertionError, RuntimeError)):
            CODEC.encode_item(x, max_seq_len=96, include_trace=True)
