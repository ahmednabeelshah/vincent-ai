"""Offline tests for timeout receipt synthesis; no model or network access."""
import unittest

from ci_run import make_timeout_receipt, parse_timeout_layer_rows


class TimeoutReceiptTests(unittest.TestCase):
    def test_parse_literal_layer_rows_only(self):
        log = (
            "16:43:22 layer 0 {'layer': 0, 'max_abs': 0.0, 'n_diff': 0, 'bit_identical': True}\n"
            "16:45:56 layer 1 {'layer': 1, 'max_abs': 0.0, 'n_diff': 0, 'bit_identical': True}\n"
            "16:46:00 exception https://signed.example.invalid/token=secret\n"
            "16:46:01 layer 2 {'layer': 2, 'bad': __import__('os').system('false')}\n"
        )
        rows = parse_timeout_layer_rows(log)
        self.assertEqual([row["layer"] for row in rows], [0, 1])
        self.assertTrue(all(row["bit_identical"] for row in rows))

    def test_partial_receipt_preserves_knowns_and_leaves_unknowns_null(self):
        step = {
            "id": "004-owner-approved-four-token-bf16",
            "stage": "full",
            "args": ["--max-response-bytes", "342523641856", "--max-range-attempts", "1"],
        }
        parent = {
            "id": "004-owner-approved-four-token-bf16",
            "model": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
            "revision": "9d90cf8fca1bf7b7acca42d3fc9ae694a2194069",
            "prompt_sha256": "3cfab23506323df5315887e33a2cf54d70d0f4ff408e472620f149152d084be5",
            "owner_authorization": "explicit in-chat",
        }
        log = "16:43:22 layer 0 {'layer': 0, 'max_abs': 0.0, 'n_diff': 0, 'bit_identical': True}\n"
        rec = make_timeout_receipt(step, parent, log, "123", "abc123", 1500.4, 1500)
        self.assertEqual(rec["status"], "INCOMPLETE_TIMEOUT")
        self.assertEqual(rec["completed_layer_comparisons"], 1)
        self.assertEqual(rec["last_completed_layer"], 0)
        self.assertEqual(rec["response_body_bytes"], None)
        self.assertEqual(rec["max_response_body_bytes"], 342523641856)
        self.assertEqual(rec["max_range_attempts"], 1)
        self.assertFalse(rec["checkpoint_requested"])
        self.assertFalse(rec["checkpoint_written"])
        self.assertIsNone(rec["checkpoint_artifact_uploaded"])
        self.assertFalse(rec["receipt_generated_by_run_stage"])
        self.assertEqual(len(rec["log_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
