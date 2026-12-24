import pathlib
import unittest


ROOT = pathlib.Path(__file__).resolve().parents[1]


class NativeH003BudgetContractTests(unittest.TestCase):
    def test_full_panel_and_generation_contract_are_preserved(self):
        source = (ROOT / "scripts" / "vincent_native_v9b.py").read_text()
        self.assertIn('len(tasks) != 176', source)
        self.assertIn('batch_size=1, max_new_tokens=64', source)
        self.assertIn('max_new_tokens=64, temperature=0.0', source)
        self.assertIn('if single["generated_ids"] != outputs[index]["generated_ids"]:', source)

    def test_phase_timing_logs_are_aggregate_only(self):
        source = (ROOT / "scripts" / "vincent_native_v9b.py").read_text()
        self.assertIn('"native_phase": "h003_full_panel_inference"', source)
        self.assertIn('"native_phase": "h003_greedy_parity"', source)
        self.assertIn('"native_phase": "h003_scoring"', source)
        self.assertIn('"native_phase": "h003_optimizer_profile"', source)
        self.assertIn('"native_phase": "h003_route_profile"', source)
        self.assertIn('"elapsed_seconds": round(', source)
        self.assertNotIn('print(task["prompt"])', source)
        self.assertNotIn('print(output["generated_text"])', source)

    def test_unaccepted_prior_stage_fails_closed_before_checkpoint_download(self):
        source = (ROOT / "scripts" / "vincent_native_v9b.py").read_text()
        self.assertIn("stage_chain_accepted(state, index)", source)
        self.assertIn('"status": "PREVIOUS_NATIVE_STAGE_NOT_ACCEPTED"', source)
        self.assertLess(
            source.index("stage_chain_accepted(state, index)"),
            source.index("provenance = download_release(bundle_dir)"),
        )

    def test_cpu_execution_budget_is_extended_without_gpu_or_cache(self):
        workflow = (ROOT / ".github" / "workflows" / "vincent-native-v9b-cpu.yml").read_text()
        self.assertIn("runs-on: ubuntu-24.04", workflow)
        self.assertIn("timeout-minutes: 35", workflow)
        self.assertIn("timeout --signal=TERM --kill-after=10s 1800s", workflow)
        self.assertIn("CUDA_VISIBLE_DEVICES: \"\"", workflow)
        self.assertNotIn("actions/cache", workflow)
        self.assertNotIn("upload-artifact", workflow)


if __name__ == "__main__":
    unittest.main()
