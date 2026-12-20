import hashlib, json, unittest
from vincent.improve.original_dataset import build_rows, build_manifest, SPECS, SPLITS, PER_SKILL, _verify

class OriginalDatasetTests(unittest.TestCase):
    def test_deterministic_and_rights_provenance(self):
        a,b=build_rows(),build_rows()
        self.assertEqual(a,b)
        self.assertEqual(len(a),len(SPECS)*len(SPLITS)*PER_SKILL)
        self.assertTrue(all(x["source_id"]=="vincent-original-arithmetic-v1" for x in a))
        self.assertTrue(all("no external source" in x["provenance"] for x in a))
        self.assertTrue(all("no third-party" in x["rights"] for x in a))
    def test_splits_disjoint_and_balanced(self):
        rows=build_rows()
        prompts={s:{x["prompt"] for x in rows if x["split"]==s} for s in SPLITS}
        self.assertFalse(prompts["train"] & prompts["dev"])
        self.assertFalse(prompts["train"] & prompts["retention"])
        self.assertFalse(prompts["dev"] & prompts["retention"])
        for s in SPLITS:
            for skill in SPECS:
                self.assertEqual(sum(x["split"]==s and x["skill"]==skill for x in rows),PER_SKILL)
    def test_independent_exact_arithmetic_verifier(self):
        for x in build_rows(): self.assertTrue(_verify(x["prompt"],x["answer"]))
        self.assertFalse(_verify("2 + 2 =","5"))
        self.assertFalse(_verify("2 + 2 =","4.0"))
    def test_manifest_hash(self):
        rows=build_rows(); m=build_manifest(rows)
        blob="".join(json.dumps(x,sort_keys=True,separators=(",",":"))+"\n" for x in rows).encode()
        self.assertEqual(m["examples_sha256"],hashlib.sha256(blob).hexdigest())
        self.assertEqual(m["row_count"],360)
        self.assertEqual(m["admission_status"],"candidate pending independent project-level review; not yet admitted for native training")

if __name__=="__main__": unittest.main()
