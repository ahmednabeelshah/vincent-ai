from pathlib import Path
import unittest

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"
WORKFLOW = WORKFLOWS / "vincent-unified-experiment-queue.yml"
CONTROLLER = WORKFLOWS / "vincent-autonomous-controller.yml"

class ExternalCodingWorkflowGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = WORKFLOW.read_text(encoding="utf-8")
        cls.controller = CONTROLLER.read_text(encoding="utf-8")

    def test_task_scoped_owner_authorization_and_unverified_cost_risk_acceptance_are_required(self):
        worker = Path(__file__).resolve().parents[1].joinpath("vincent/external_coding/worker.py").read_text(encoding="utf-8")
        self.assertNotIn("VINCENT_DATABRICKS_OWNER_AUTHORIZED", self.source)
        self.assertNotIn("VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED", self.source)
        self.assertIn('auth.get("authorized_task_id") != task.get("task_id")', worker)
        self.assertIn('auth.get("owner_authorized") is not True', worker)
        self.assertIn('auth.get("cost_risk_accepted") is not True or max_cycles != 1', worker)

    def test_live_claim_is_main_only_task_cost_scoped_and_supports_existing_push_activation(self):
        claim = self.source.split("  external-coding-claim:", 1)[1].split("\n  external-coding-propose:", 1)[0]
        self.assertIn("github.ref == 'refs/heads/main'", claim)
        self.assertIn("inputs.external_coding_only == true", claim)
        self.assertIn("github.event_name == 'workflow_dispatch' || github.event_name == 'schedule'", claim)
        self.assertNotIn("VINCENT_DATABRICKS_OWNER_AUTHORIZED", claim)
        self.assertNotIn("VINCENT_DATABRICKS_FREE_INFERENCE_CONFIRMED", claim)
        self.assertIn("needs: [contracts]", claim)
        self.assertIn("contents: write", claim)

    def test_reuses_existing_five_minute_autonomous_controller_without_new_schedule(self):
        self.assertIn("cron: '2-59/5 * * * *'", self.controller)
        external = self.controller.split("\n  external-coding:", 1)[1]
        self.assertIn("uses: ./.github/workflows/vincent-unified-experiment-queue.yml", external)
        self.assertIn("secrets: inherit", external)
        self.assertIn("github.event_name == 'push' || github.event_name == 'schedule' || github.event_name == 'workflow_dispatch'", external)
        self.assertIn("workflow_call:", self.source)
        self.assertIn("external_coding_only: true", self.controller)
        self.assertNotIn("\n  schedule:", self.source)
        self.assertNotIn("vincent-databricks-completion-watcher.yml", self.controller)

    def test_successful_unified_run_continues_through_existing_controller(self):
        self.assertIn('workflow_run:', self.controller)
        self.assertIn('workflows: ["Vincent Unified continuous research"]', self.controller)
        self.assertIn('types: [completed]', self.controller)
        external = self.controller.split("\\n  external-coding:", 1)[1]
        self.assertIn("github.event_name == 'workflow_run' && github.event.workflow_run.conclusion == 'success'", external)
        # workflow_run continuation must not execute the controller's native CPU scan.
        scan = self.controller.split("\\n  scan:", 1)[1].split("\\n  external-coding:", 1)[0]
        self.assertNotIn("github.event_name == 'workflow_run'", scan)
        self.assertIn("external_coding_only: true", external)

    def test_reusable_coding_call_does_not_start_native_research_cycle(self):
        self.assertIn("external_coding_only:", self.source)
        claim = self.source.split("  external-coding-claim:", 1)[1].split("\n  external-coding-propose:", 1)[0]
        self.assertIn("inputs.external_coding_only == true", claim)
        cycle = self.source.split("\n  cycle:", 1)[1]
        self.assertIn("inputs.external_coding_only != true", cycle)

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
