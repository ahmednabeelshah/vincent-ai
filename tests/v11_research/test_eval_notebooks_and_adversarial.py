"""Unit, adversarial, and Databricks notebook contract tests for Vincent AI V11 Research."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory

import nbformat

from scripts.v11_research.build_databricks_notebooks import (
    build_a10g_training_notebook, build_cpu_screening_notebook, validate_notebook_contract,
)
from vincent.v11_research.eval_suite import (
    SEVEN_DOMAINS,
    build_seven_domain_heldout_suite,
    compare_baseline_vs_candidate,
    evaluate_responder_on_seven_domains,
    holm_bonferroni_adjust,
    mcnemar_exact_p,
    scan_python_code_security,
)
from vincent.v11_research.experiments import classify_negative_transfer, run_compute_matched_cpu_screening

ROOT = Path(__file__).resolve().parents[2]


def _reference_oracle(tasks):
    def _respond(prompt: str) -> str:
        for t in tasks:
            if t["prompt"] != prompt:
                continue
            tid = t["id"]
            if tid == "instr_json_trade_plan":
                return json.dumps({"symbol": "BTCUSDT", "action": "hold", "max_risk_pct": 0.015})
            if tid == "instr_json_audit_gate":
                return json.dumps({"admitted": False, "reason": "pending_rights", "sha256": "a" * 64})
            return f"ANSWER: {t['expected']}"
        return ""

    return _respond


class TestSevenDomainEvalAndNotebooks(unittest.TestCase):
    def test_01_seven_domain_suite_coverage_stats_and_contamination(self) -> None:
        tasks, meta = build_seven_domain_heldout_suite(seed=20261214)
        self.assertEqual(meta["task_count"], 21)
        self.assertEqual(tuple(meta["domains"]), SEVEN_DOMAINS)
        for d in SEVEN_DOMAINS:
            self.assertEqual(meta["tasks_per_domain"][d], 3)

        base_rep = evaluate_responder_on_seven_domains("null_baseline", lambda _: "", tasks=tasks)
        cand_rep = evaluate_responder_on_seven_domains("oracle_verifier_test", _reference_oracle(tasks), tasks=tasks)
        self.assertEqual(base_rep["overall"]["rate"], 0.0)
        self.assertEqual(cand_rep["overall"]["rate"], 1.0)
        self.assertTrue(cand_rep["overall"]["exceeds_majority"])

        cmp = compare_baseline_vs_candidate(base_rep, cand_rep)
        self.assertEqual(cmp["wins"], 18)
        self.assertEqual(cand_rep["overall"]["unscored"], 3)
        self.assertFalse(cmp["gates"]["all_domains_scored"])
        self.assertEqual(cmp["regressions"], 0)
        self.assertLess(cmp["mcnemar_exact_p"], 1e-5)
        self.assertTrue(cmp["gates"]["statistically_significant_p05"])
        self.assertTrue(cmp["gates"]["zero_capability_regressions"])

        # Holm-Bonferroni correction & exact McNemar
        adj = holm_bonferroni_adjust({"a": 0.01, "b": 0.04, "c": 0.20})
        self.assertEqual(adj["a"], 0.03)
        self.assertEqual(adj["b"], 0.08)
        self.assertEqual(adj["c"], 0.20)
        self.assertEqual(mcnemar_exact_p(0, 0), 1.0)

        # Contamination check catches leaked prompt
        leaked = evaluate_responder_on_seven_domains(
            "leaked_test", lambda _: "", tasks=tasks, training_texts=[("tr0", tasks[0]["prompt"], None)]
        )
        self.assertFalse(leaked["contamination_audit"]["contamination_clean"])

    def test_02_adversarial_coding_payloads_fail_static_scan(self) -> None:
        attacks = [
            "import os\nos.system('id')",
            "eval('1+1')",
            "open('/etc/passwd').read()",
            "().__class__.__bases__[0].__subclasses__()",
            "def f(): return __import__('socket')",
        ]
        for payload in attacks:
            safe, violations = scan_python_code_security(payload)
            self.assertFalse(safe)
            self.assertGreaterEqual(len(violations), 1)
        self.assertFalse(scan_python_code_security("x" * 8193)[0])

    def test_03_databricks_notebooks_contract_and_runtime_cells(self) -> None:
        expected = [build_cpu_screening_notebook(), build_a10g_training_notebook()]
        paths = sorted((ROOT / "notebooks" / "v11_research").glob("*.ipynb"))
        self.assertEqual(len(paths), 2)
        for path, built in zip(paths, expected):
            nb = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(nb, built)
            nbformat.validate(nbformat.from_dict(nb))
            validate_notebook_contract(nb, path.name)

        def run_cells(nb, ns):
            for cell in nb["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), "<checked-in notebook>", "exec"), ns)
            return ns["CONSOLIDATED_RESULTS"]

        widgets = SimpleNamespace(text=lambda *_: None, get=lambda _: "")
        receipt = run_cells(expected[1], {"dbutils": SimpleNamespace(widgets=widgets)})
        self.assertEqual(receipt["status"], "DRY_RUN_PREFLIGHT_OK")
        self.assertEqual(receipt["steps_executed"], 0)
        self.assertFalse(receipt["provider_admission_verified"])
        pinned_root = SimpleNamespace(text=lambda *_: None, get=lambda name: str(ROOT) if name == "vincent_git_root" else "")
        receipt = run_cells(expected[1], {"dbutils": SimpleNamespace(widgets=pinned_root)})
        self.assertEqual(receipt["steps_executed"], 0)
        # Execute the CPU notebook entrypoint with a small fixture budget.
        from unittest.mock import patch
        with TemporaryDirectory() as tmp:
            with patch("vincent.v11_research.experiments.run_compute_matched_cpu_screening",
                       side_effect=lambda **_: run_compute_matched_cpu_screening(
                           seeds=(11,), max_steps=4, state_dir=Path(tmp)
                       )):
                receipt = run_cells(expected[0], {"dbutils": SimpleNamespace(widgets=widgets)})
        self.assertEqual(receipt["screening"]["evidence_classification"], "SYNTHETIC_CPU_SCREENING_ONLY")

    def test_04_end_to_end_cpu_screening_runner(self) -> None:
        with TemporaryDirectory() as tmp:
            res = run_compute_matched_cpu_screening(seeds=(11,), max_steps=6, state_dir=Path(tmp))
            reused = run_compute_matched_cpu_screening(seeds=(11,), max_steps=6, state_dir=Path(tmp))
        self.assertEqual(reused["engineering_verifications"]["completed_arm_cache_hits"], 5)
        self.assertEqual(res["summary_by_arm"], reused["summary_by_arm"])
        self.assertEqual(res["summary_by_arm"]["sft_only_control"], res["summary_by_arm"]["v11_sequence_level_kd"])
        self.assertEqual(res["optimizer_budget"]["updates"], 6)
        self.assertEqual(res["record_counts"]["heldout"], 24)
        self.assertEqual(classify_negative_transfer({"ci_low": 0.06, "ci_high": 0.09}), "NEGATIVE_TRANSFER")
        self.assertEqual(classify_negative_transfer({"ci_low": -0.03, "ci_high": 0.09}), "INCONCLUSIVE")
        self.assertEqual(res["evidence_classification"], "SYNTHETIC_CPU_SCREENING_ONLY")
        self.assertTrue(res["engineering_verifications"]["parent_weights_immutable_all_seeds"])
        self.assertTrue(res["engineering_verifications"]["exact_mid_run_resume_bit_identical"])
        self.assertTrue(res["leakage_audit"]["contamination_clean"])


if __name__ == "__main__":
    unittest.main()
