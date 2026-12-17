import unittest,random,copy
from .reconstruct import FAMILIES,SPECS,verify
from .admission import blockers,REQUIRED
class Contracts(unittest.TestCase):
    def test_source(self):
        rng=random.Random(717)
        for name in SPECS:
            row=FAMILIES[name.split(".")[0]].generate(rng,"train",name).to_dict()
            self.assertEqual(verify(row)[0],"verified",name)
            row["reference"]+="\nANSWER: 0"
            self.assertNotEqual(verify(row)[0],"verified")
    def test_empty_admission(self):
        self.assertGreaterEqual(len(blockers({})),len(REQUIRED))
    def test_bound_and_binding(self):
        d=dict(entry_commit="a"*40,engine_commit="b"*40,curriculum_digest="c"*64,panel_digest="d"*64,parent_manifest_digest="e"*64,experiment_digest="f"*64,mode="exact",approximate_dispatch=False,journal="native",new_binding=True,optimizer_policy="fresh_matched_fork",recovery_release=485753315,updates_per_arm=4,arms=2)
        d["evidence"]={k:dict(verified=True,receipt_sha256="a"*64,experiment_digest=d["experiment_digest"]) for k in REQUIRED}
        self.assertEqual(blockers(d),[])
        for k in REQUIRED:
            bad=copy.deepcopy(d);bad["evidence"][k]["experiment_digest"]="0"*64;self.assertIn(k,blockers(bad))
        d["approximate_dispatch"]=True;self.assertIn("exact_mode",blockers(d))
        d["updates_per_arm"]=5;self.assertIn("pilot_bound",blockers(d))
