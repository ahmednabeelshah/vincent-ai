from pathlib import Path
import unittest

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "vincent-unified-experiment-queue.yml"

class ExternalCodingWorkflowGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = WORKFLOW.read_text(encoding="utf-8")

    def test_owner_authorization_is_separate_from_billing_verification(self):
        self.assertIn("vars.VINCENT_DATABRICKS_OWNER_AUTHORIZED == 'true'", self.source)
        self.assertIn("vars.VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == 'false'", self.source)
        self.assertIn("vars.VINCENT_GROQ_FREE_TIER_CONFIRMED == 'true'", self.source)
        self.assertNotIn("vars.VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED == 'true'", self.source)

    def test_live_claim_is_scheduled_main_only_and_fails_closed(self):
        claim = self.source.split("  external-coding-claim:", 1)[1].split("\n  external-coding-propose:", 1)[0]
        self.assertIn("github.ref == 'refs/heads/main'", claim)
        self.assertIn("github.event_name == 'workflow_dispatch' || github.event_name == 'schedule'", claim)
        self.assertIn("vars.VINCENT_GROQ_FREE_TIER_CONFIRMED == 'true'", claim)
        self.assertIn("cron: '*/15 * * * *'", self.source)
        self.assertIn("GROQ_API_KEY", self.source)
        self.assertIn("VINCENT_EXTERNAL_CODING_PROVIDER: groq", self.source)
        self.assertIn("needs.contracts.result == 'skipped'", claim)
        self.assertIn("contents: write", claim)

    def test_proposal_test_and_publication_remain_separate_jobs(self):
        for name in ("external-coding-propose:", "external-coding-test:", "external-coding-publish:"):
            self.assertIn("\n  " + name, self.source)
        self.assertIn("candidate_ready == 'true'", self.source)
        self.assertIn("Only the independently tested exact candidate/base/task may be published", Path(__file__).resolve().parents[1].joinpath("vincent/external_coding/worker.py").read_text(encoding="utf-8"))

if __name__ == "__main__":
    unittest.main()
