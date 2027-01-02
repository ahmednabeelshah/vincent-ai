import json
import unittest
from unittest.mock import Mock
from scripts import vincent_model_coder as M
from scripts import vincent_controller as C

GOOD = """def compare_cpu_samples(parent_ms, candidate_ms):
    if not parent_ms or len(parent_ms) != len(candidate_ms):
        raise ValueError("mismatch")
    p = sorted(parent_ms)
    c = sorted(candidate_ms)
    n = len(p)
    return (p[n//2], c[n//2], p[n//2]/c[n//2])
"""

class ModelCoder(unittest.TestCase):
    def test_model_pin(self):
        self.assertEqual(len(M.REVISION), 40)
        self.assertEqual(M.MODEL, "Qwen/Qwen2.5-Coder-1.5B-Instruct")

    def test_review_receipt(self):
        result = M.proposal(GOOD)
        self.assertEqual(result["state"], "MODEL_SOURCE_GENERATED_REVIEW_REQUIRED")
        self.assertTrue(M.validate_receipt(result))
        self.assertFalse(result["executed"])
        self.assertFalse(result["approval"])

    def test_bad_output(self):
        for code in ("import os", GOOD+"\nprint(1)", GOOD.replace("sorted(parent_ms)", "open('secret')"),
                     GOOD.replace("sorted(parent_ms)", "parent_ms.sort()")):
            self.assertEqual(M.proposal(code)["state"], "MODEL_OUTPUT_REJECTED")

    def test_tamper(self):
        item = M.proposal(GOOD)
        item["source_sha256"] = "a"*64
        self.assertFalse(M.validate_receipt(item))

    def test_reuse_and_pause(self):
        api = Mock()
        rec = M.proposal(GOOD)
        body = C.MARKER+"\n```json\n"+json.dumps({"model_coding":rec})+"\n```"
        api.get.return_value = {"title":C.TITLE,"state":"open","body":body}
        self.assertEqual(M.prior_receipt(api), rec)
        api.get.return_value["state"] = "closed"
        with self.assertRaises(ValueError):
            M.prior_receipt(api)

    def test_no_blind_retry(self):
        api = Mock()
        rec = M.result("MODEL_UNAVAILABLE")
        api.get.return_value = {"title":C.TITLE,"state":"open","body":C.MARKER+
            "\n```json\n"+json.dumps({"model_coding":rec})+"\n```"}
        self.assertEqual(M.prior_receipt(api), rec)
