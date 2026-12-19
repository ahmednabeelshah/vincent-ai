"""The queue script must not import vincent.unified, so this test proves that the reviewed registry ids are exactly the bridge ids."""
import json,unittest
from pathlib import Path
from scripts import vincent_experiment_queue as q
from vincent.unified.queue_bridge import Hypothesis

ROOT=Path(__file__).resolve().parent.parent
HANDOFF=ROOT/"docs/research_intelligence/unified/EXECUTION_HANDOFF.md"
class RegistryMatchesBridge(unittest.TestCase):
    def setUp(self):
        self.entries=json.loads(q.REGISTRY.read_text())["entries"]
    def test_ids_and_config_hashes_equal_the_bridge_identity(self):
        for e in self.entries:
            h=Hypothesis(e["system"],e["name"],e["config"],e["parent_checkpoint"],e["execution"],e["rationale"])
            self.assertEqual(h.experiment_id,e["id"],e["name"])
            self.assertEqual(h.config_hash,e["config_hash"],e["name"])
            self.assertEqual(e["claimable"],e["execution"]=="github_public_cpu")
            self.assertEqual(e["config"]["hypothesis"],e["name"])
    def test_pin_matches_file_and_registry_is_small_and_expected(self):
        import hashlib
        self.assertEqual(hashlib.sha256(q.REGISTRY.read_bytes()).hexdigest(),q.REGISTRY_SHA256)
        self.assertEqual([e["name"] for e in self.entries],
                         ["actual_617m_baseline_readonly","actual_617m_scratch2_vs_direct_lm_head","stage2_replication_seeds_4_7",
                          "codex_native_dispatch_diagnostic","gemini_recursive_adaptive_parity_diagnostic"])
        self.assertEqual(self.entries[1]["after"],self.entries[0]["id"])
        self.assertEqual(self.entries[3]["after"],self.entries[0]["id"])
        self.assertEqual(self.entries[4]["after"],self.entries[3]["id"])    # one native lease: baseline, then Codex, then Gemini
    def test_rejected_hypotheses_are_not_requeued_and_receipts_stay_negative(self):
        receipts=[json.loads(l) for l in q.RECEIPTS.read_text().splitlines()]
        rejected={r["experiment_id"]:r["hypothesis"] for r in receipts if r["decision"]=="rejected"}
        self.assertTrue({"frontier_cell_weighting","fail_cell_fresh","backtrack_vs_restart_correction","staged_curriculum"}<=set(rejected.values()))
        self.assertFalse({e["id"] for e in self.entries}&set(rejected))
        for r in receipts:   # nothing in the receipts may claim an actual-model acceptance without a real run id
            if r["evidence_class"]=="actual_model" and r["decision"]=="accepted":self.assertTrue(r["run_id"])
    def test_actual_model_entries_carry_the_reviewed_artifact_identity(self):
        for e in self.entries[:2]:
            a=e["artifact"]
            self.assertEqual(len(a["commit"]),40);self.assertEqual(len(a["local_bundle_digest"]),64);self.assertEqual(len(a["entry_sha256"]),64)
            self.assertEqual(e["config"]["native_commit"],a["commit"])
            self.assertEqual(e["execution"],"databricks_private_cpu")
        self.assertIsNone(self.entries[2]["artifact"])
    def test_new_diagnostic_entries_are_handoff_only_and_never_claimable(self):
        codex,gemini=self.entries[3],self.entries[4]
        for e in (codex,gemini):
            self.assertEqual(e["execution"],"databricks_private_cpu");self.assertFalse(e["claimable"])
            a=e["artifact"]
            self.assertEqual(len(a["commit"]),40);self.assertEqual(len(a["local_bundle_digest"]),64);self.assertEqual(len(a["entry_sha256"]),64)
            self.assertEqual(e["config"]["native_commit"],a["commit"])
        self.assertEqual(codex["config"]["optimizer_steps"],0)
        self.assertEqual(codex["config"]["parameter_basis"]["restored"]["parameters"],73586059)
        self.assertEqual(codex["config"]["parameter_basis"]["promoted"]["parameters"],617426443)
        self.assertEqual(gemini["config"]["optimizer_steps"],6)             # adapter only, in memory; never claimed as zero
        self.assertFalse(gemini["config"]["dependencies_pinned_by_bundle"])
        self.assertEqual(q.handoffs(self.entries,set()),[e["name"] for e in self.entries])
        self.assertEqual(q.next_unified({},self.entries,set()),"")           # nothing here can ever be claimed by the public queue
    def test_every_handoff_entry_is_described_in_the_execution_handoff(self):
        text=HANDOFF.read_text()
        for e in self.entries:
            self.assertIn(e["id"],text);self.assertIn(e["name"],text)
if __name__=="__main__":unittest.main()
