import json
import pathlib
import re
import unittest
from decimal import Decimal

from scripts.vincent_native_v9b_diagnostics import (
    MIB,
    build_chunk_plan,
    candidate_batch_sizes,
    choose_initial_batch_size,
    compact_diagnostics_for_receipt,
    compare_state_digests,
    finalize_progress_state,
    merge_chunk_diagnostics,
    new_progress_state,
    record_chunk_progress,
    select_representative_indices,
    summarize_output_diagnostics,
    validate_progress,
)


ROOT = pathlib.Path(__file__).resolve().parents[1]


def _numeric_answer(text):
    matches = re.findall(r"(?m)^ANSWER:\s*([+-]?\d+(?:\.\d+)?)\s*$", text)
    return Decimal(matches[0]) if len(matches) == 1 else None


class NativeH003BudgetContractTests(unittest.TestCase):
    def test_full_panel_and_generation_contract_are_preserved(self):
        source = (ROOT / "scripts" / "vincent_native_v9b.py").read_text()
        self.assertIn('len(tasks) != 176', source)
        self.assertIn('batch_size=1, max_new_tokens=64', source)
        self.assertIn('max_new_tokens=64, temperature=0.0', source)
        self.assertIn('if single["generated_ids"] != outputs[index]["generated_ids"]:', source)
        self.assertIn("restore_expanded_checkpoint", source)
        self.assertIn("_verify_shards_against_model", source)
        self.assertIn("_select_adaptive_batch_size", source)
        self.assertIn("PARTIAL_PROGRESS_SAVED", source)
        self.assertIn("PROGRESS_PATH", source)
        self.assertIn("parse_expected", source)
        self.assertNotIn("numeric_answer(str(truth))", source)
        self.assertNotIn("numeric_answer_fn(str(expected))", source)
        self.assertNotIn('row["provenance"]["exact_answer"]', source)
        self.assertNotIn("max_length=96", source)
        self.assertIn("for max_length in (256, 384, 512):", source)
        self.assertIn('"native_phase": "pilot_batches_encoded"', source)
        self.assertIn('"baseline_heldout_ce_mean"', source)

    def test_phase_timing_logs_are_aggregate_only(self):
        source = (ROOT / "scripts" / "vincent_native_v9b.py").read_text()
        self.assertIn('"native_phase": "h003_reference_comparison"', source)
        self.assertIn('"native_phase": "h003_adaptive_batch_select"', source)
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

    def test_adaptive_batch_selection_and_fallback_order(self):
        self.assertEqual(choose_initial_batch_size(4096 * MIB, 2500 * MIB), 4)
        self.assertEqual(choose_initial_batch_size(4096 * MIB, 3400 * MIB), 2)
        self.assertEqual(choose_initial_batch_size(4096 * MIB, 3900 * MIB), 1)
        self.assertEqual(choose_initial_batch_size(None, None), 4)
        self.assertEqual(candidate_batch_sizes(4), [4, 2, 1])
        self.assertEqual(candidate_batch_sizes(2), [2, 1])
        self.assertEqual(candidate_batch_sizes(1), [1])

    def test_chunk_diagnostics_merge_and_privacy(self):
        tasks = [
            {"panel": "p1", "family": "scanner", "prompt": "SECRET_PROMPT_1", "expected": "1"},
            {"panel": "p1", "family": "scanner", "prompt": "SECRET_PROMPT_2", "expected": "0"},
            {"panel": "p2", "family": "add", "prompt": "SECRET_PROMPT_3", "expected": "5"},
            {"panel": "p2", "family": "add", "prompt": "SECRET_PROMPT_4", "expected": "9"},
        ]
        outputs = [
            {"generated_ids": [10, 11, 2], "generated_text": "ANSWER: 1"},
            {"generated_ids": [10, 12, 6], "generated_text": "ANSWER: 1"},
            {"generated_ids": [20] * 64, "generated_text": "no format here 7"},
            {"generated_ids": [], "generated_text": ""},
        ]
        full = compact_diagnostics_for_receipt(
            summarize_output_diagnostics(
                tasks, outputs, stop_eos_id=2, stop_end_id=6, max_new_tokens=64,
                numeric_answer_fn=_numeric_answer,
            )
        )
        c1 = summarize_output_diagnostics(
            tasks[:2], outputs[:2], stop_eos_id=2, stop_end_id=6, max_new_tokens=64,
            numeric_answer_fn=_numeric_answer,
        )
        c2 = summarize_output_diagnostics(
            tasks[2:], outputs[2:], stop_eos_id=2, stop_end_id=6, max_new_tokens=64,
            numeric_answer_fn=_numeric_answer,
        )
        merged = compact_diagnostics_for_receipt(merge_chunk_diagnostics([c1, c2]))
        self.assertEqual(merged, full)
        self.assertEqual(merged["exact_correct"], 1)
        self.assertEqual(merged["parsed_count"], 2)
        self.assertEqual(merged["empty_count"], 1)
        self.assertEqual(merged["stopped_eos_count"], 1)
        self.assertEqual(merged["stopped_end_count"], 1)
        self.assertEqual(merged["hit_max_tokens_count"], 1)
        self.assertEqual(merged["predicted_1_count"], 2)
        self.assertEqual(select_representative_indices(tasks), [0, 1, 2, 3])
        serialized = json.dumps(merged)
        self.assertNotIn("SECRET_PROMPT", serialized)
        self.assertNotIn("ANSWER: 1", serialized)
        self.assertNotIn("no format here", serialized)

    def test_state_digest_comparison_and_progress_validation(self):
        a = [((4, 4), "torch.float32", True, "aaa"), ((2,), "torch.int8", True, "bbb")]
        self.assertTrue(compare_state_digests(a, a)["state_all_exact"])
        b = [((4, 4), "torch.float32", False, "ccc"), ((2,), "torch.float32", True, "bbb")]
        diff = compare_state_digests(a, b)
        self.assertFalse(diff["state_all_exact"])
        self.assertEqual(diff["state_value_mismatch_count"], 1)
        self.assertEqual(diff["state_finite_mismatch_count"], 1)
        self.assertEqual(diff["state_shape_or_dtype_mismatch_count"], 1)

        plan = build_chunk_plan([0, 1, 2, 3], chunk_size=2)
        self.assertEqual(plan, [[0, 1], [2, 3]])
        prog = new_progress_state(
            release_id=484448688, panel_sha256="p", script_sha256="s", chunk_size=2, total_tasks=4
        )
        record_chunk_progress(
            prog,
            chunk_index=0,
            chunk_diagnostics={"total": 2},
            batch_size=4,
            parity_checks_added=2,
            elapsed_seconds=1.5,
            cpu_seconds=3.0,
            peak_rss_bytes=1024,
        )
        self.assertTrue(validate_progress(prog, release_id=484448688, panel_sha256="p", script_sha256="s", total_tasks=4))
        self.assertFalse(validate_progress(prog, release_id=1, panel_sha256="p", script_sha256="s", total_tasks=4))
        self.assertFalse(validate_progress(prog, release_id=484448688, panel_sha256="other", script_sha256="s", total_tasks=4))
        self.assertFalse(validate_progress(prog, release_id=484448688, panel_sha256="p", script_sha256="other", total_tasks=4))
        done = finalize_progress_state(prog, parent_run_id="123")
        self.assertEqual(done["status"], "COMPLETED")
        self.assertFalse(validate_progress(done, release_id=484448688, panel_sha256="p", script_sha256="s", total_tasks=4))



    def test_native_optimizer_arms_replay_identical_cpu_rng_streams(self):
        source = (ROOT / "scripts" / "vincent_native_v9b.py").read_text()
        self.assertIn("random.seed(seed)", source)
        self.assertIn("np.random.seed(seed & 0xFFFFFFFF)", source)
        self.assertIn("paired_torch_rng = torch.random.get_rng_state()", source)
        self.assertIn("torch.random.set_rng_state(paired_torch_rng)", source)
        self.assertIn('"paired_rng": all(r.get("paired_rng") is True for r in results)', source)
        self.assertIn('if not summary["paired_rng"]:', source)

if __name__ == "__main__":
    unittest.main()
