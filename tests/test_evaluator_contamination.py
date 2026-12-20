import unittest
from vincent.neural_fusion.evaluator_contamination import screen

def row(i,p,r="an answer"): return {"id":str(i),"prompt":p,"response":r}

class Tests(unittest.TestCase):
    def test_screen_distinct_streams_and_late_leak(self):
        hold=[row("e","Find the value of this protected question about a red cube with four sides and a blue face")]
        data=[row(1,"How do plants grow?"),row(2,"how do plants grow?"),
              row(3,"different question",hold[0]["prompt"].upper())]
        r=screen(data,hold,expected_candidate_rows=3,expected_protected_rows=1)
        self.assertEqual((r["accepted_rows"],r["rejected_overlap_rows"],r["rejected_duplicate_prompt_rows"]),(1,1,1))
        self.assertEqual(r["contamination_checked_rows"],3)
        self.assertTrue(r["requires_independent_semantic_review"])
        self.assertNotIn("red cube",str(r))
    def test_short_contiguous(self):
        r=screen([row(1,"prefix x + y suffix")],[row(2,"x + y")],
                 expected_candidate_rows=1,expected_protected_rows=1)
        self.assertEqual(r["accepted_rows"],0)
    def test_near_without_contiguous13(self):
        p="one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty"
        q=p.replace("ten","altered")
        # A longer pair keeps Jaccard >= .65 after one internal substitution.
        p+=" twentyone twentytwo twentythree twentyfour twentyfive"
        q+=" twentyone twentytwo twentythree twentyfour twentyfive"
        r=screen([row(1,q)],[row(2,p)],expected_candidate_rows=1,expected_protected_rows=1)
        self.assertEqual(r["rejected_overlap_rows"],1)
    def test_no_partial_receipt(self):
        data=[row(1,"foo")]; hold=[row(2,"bar")]
        for opts in ({"expected_candidate_rows":2,"expected_protected_rows":1},
                     {"expected_candidate_rows":1,"expected_protected_rows":2},
                     {"expected_candidate_rows":1,"expected_protected_rows":1,"max_work":1}):
            with self.assertRaises(ValueError): screen(data,hold,**opts)
    def test_duplicate_id(self):
        with self.assertRaises(ValueError):
            screen([row(1,"a"),row(1,"b")],[row(2,"c")],
                   expected_candidate_rows=2,expected_protected_rows=1)
    def test_stable_order_sensitive_digest(self):
        data=[row(1,"abc"),row(2,"def")]; hold=[row(3,"protected")]
        a=screen(data,hold,expected_candidate_rows=2,expected_protected_rows=1)
        b=screen(data,hold,expected_candidate_rows=2,expected_protected_rows=1)
        c=screen(list(reversed(data)),hold,expected_candidate_rows=2,expected_protected_rows=1)
        self.assertEqual(a,b)
        self.assertNotEqual(a["filtered_manifest_sha256"],c["filtered_manifest_sha256"])
if __name__=="__main__": unittest.main()
