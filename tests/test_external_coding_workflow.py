from pathlib import Path
import unittest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "vincent-unified-experiment-queue.yml"

class ExternalCodingWorkflowGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = WORKFLOW.read_text(encoding="utf-8")

    def test_owner_authorization_and_zero_cost_attestation_are_both_required(self):
        self.assertIn("vars.VINCENT_DATABRICKS_OWNER_AUTHORIZED == 'true'", self.source)
        self.assertIn("vars.VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == 'true'", self.source)
        self.assertNotIn("vars.VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == 'false'", self.source)

    def test_live_claim_is_manual_main_only_and_fails_closed(self):
        claim = self.source.split("  external-coding-claim:", 1)[1].split("\n  external-coding-propose:", 1)[0]
        self.assertIn("github.ref == 'refs/heads/main'", claim)
        self.assertIn("github.event_name == 'workflow_dispatch'", claim)
        self.assertIn("needs.contracts.result == 'skipped'", claim)
        self.assertIn("contents: write", claim)

    def test_proposal_runs_after_dispatch_with_skipped_contracts(self):
        proposal = self.source.split("  external-coding-propose:", 1)[1].split("\n  external-coding-test:", 1)[0]
        self.assertIn("if: always() && needs.external-coding-claim.result == 'success' && needs.external-coding-claim.outputs.claimed == 'true'", proposal)

    def test_candidate_ready_output_is_verified_from_uploaded_artifact_files(self):
        proposal = self.source.split("  external-coding-propose:", 1)[1].split("\n  external-coding-test:", 1)[0]
        self.assertIn("id: candidate-ready", proposal)
        self.assertIn("steps.candidate-ready.outputs.candidate_ready", proposal)
        self.assertIn("steps.candidate-ready.outputs.base_sha", proposal)
        self.assertIn('metadata.get("status") == "AWAITING_ISOLATED_TEST"', proposal)
        self.assertIn('metadata.get("review_verdict") == "PASS"', proposal)
        self.assertIn('hashlib.sha256(patch).hexdigest() == metadata.get("patch_sha256")', proposal)
        test_job = self.source.split("  external-coding-test:", 1)[1].split("\n  external-coding-publish:", 1)[0]
        self.assertIn("needs.external-coding-propose.outputs.candidate_ready == 'true'", test_job)

    def test_proposal_test_and_publication_remain_separate_jobs(self):
        for name in ("external-coding-propose:", "external-coding-test:", "external-coding-publish:"):
            self.assertIn("\n  " + name, self.source)
        self.assertIn("candidate_ready == 'true'", self.source)
        self.assertIn("Only the independently tested exact candidate/base/task may be published", Path(__file__).resolve().parents[1].joinpath("vincent/external_coding/worker.py").read_text(encoding="utf-8"))

if __name__ == "__main__":
    unittest.main()
