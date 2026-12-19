import unittest,copy,tempfile
from pathlib import Path
from .round8_adapter import verify_adapter,source_exact
from .admit import RECOVERY_SOURCE
from experiments.v9b_round7_origin.admission import REQUIRED,blockers
class ReferenceContract(unittest.TestCase):
    def fixture(self):
        p=dict(entry_commit="a"*40,engine_commit=RECOVERY_SOURCE,curriculum_digest="b"*64,panel_digest="c"*64,parent_manifest_digest="d"*64,experiment_digest="e"*64,mode="exact",approximate_dispatch=False,journal="native",new_binding=True,optimizer_policy="fresh_matched_fork",recovery_release=485753315,updates_per_arm=4,arms=2,execution_profile="native_reference")
        p["evidence"]={("native_reference_compatibility" if k=="codex_round8_ack" else k):dict(verified=True,receipt_sha256="f"*64,experiment_digest="e"*64) for k in REQUIRED}
        return dict(plan=p,native_recovery_source=RECOVERY_SOURCE,exact_adapter_verified=True)
    def test_native_source_pins(self):
        root=Path(__file__).resolve().parents[2]
        self.assertTrue(source_exact(root));self.assertTrue(verify_adapter(self.fixture(),root))
    def test_missing_gate_and_wrong_profile(self):
        root=Path(__file__).resolve().parents[2]
        g=self.fixture();del g["plan"]["evidence"]["protected_split_firewall"]
        self.assertFalse(verify_adapter(g,root))
        g=self.fixture();g["plan"]["execution_profile"]="round8_exact"
        self.assertFalse(verify_adapter(g,root))
        g=self.fixture();g["plan"]["approximate_dispatch"]=True
        self.assertFalse(verify_adapter(g,root))
    def test_native_commit_and_source_drift(self):
        g=self.fixture()
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(verify_adapter(g,tmp))
        g["plan"]["engine_commit"]="a"*40
        self.assertIn("native_reference_source",blockers(g["plan"]))
    def test_no_default_fallback(self):
        self.assertFalse(verify_adapter({"exact_adapter_verified":True},None))
