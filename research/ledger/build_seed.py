"""Rebuild research/ledger/ledger.jsonl and catalog.json from the documented results (docs/research_intelligence/LEARNING_CONTROL_GAPB_RESULT_20261222.md,
the native pilot receipts and the coordinator receipts on issue 19). Stand-in records are scope standin; only measured native receipts are scope native."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from vincent.research_ledger import ledger  # noqa: E402

GAPB = "docs/research_intelligence/LEARNING_CONTROL_GAPB_RESULT_20261222.md"
S = [
    ("gapb_C", "standin", "copy_weight3", "copy_number_acc", "SUPPORTED", {"gain": 0.0535}),
    ("gapb_D", "standin", "derive_weight3", "derived_number_acc", "SUPPORTED", {"gain": 0.0771}),
    ("gapb_W5", "standin", "format_weight5", "content_acc", "NOT_SUPPORTED", {"gain": 0.0256, "never_repeat": True}),
    ("gapb_A", "standin", "answer_letter_weighting", "letter_acc_given_gold", "NOT_SUPPORTED", {"gain": 0.0051, "never_repeat": True}),
    ("gapb_K_long", "standin", "lookup_curriculum_long", "letter_acc_given_gold", "SUPPORTED", {"gain": 0.0449}),
    ("gapb_R1", "standin", "true_rehearsal_R1", "retention_content_acc", "SUPPORTED", {"gain": 0.036, "note": "margin over the response swapped null, most of the gain over control is format maintenance"}),
    ("gapb_R4", "standin", "true_rehearsal_R4", "retention_content_acc", "SUPPORTED", {"gain": 0.0726, "note": "margin over the response swapped null"}),
    ("gapb_banks", "standin", "bank_inclusion", "content_acc", "NOT_SUPPORTED", {"gain": 0.027, "note": "smaller of nobank 0.0270 and bankperm 0.0385 at native160; BANKS_NOT_SHOWN_USEFUL, random stand-in banks only"}),
    ("gapa_Wtemplate02", "standin", "template_weight_0.2", "copy_number_acc", "NOT_SUPPORTED", {"never_repeat": True}),
    ("gapa_sched_sampling", "standin", "scheduled_sampling", "generated_exact", "NOT_SUPPORTED", {"never_repeat": True}),
    ("gapa_K_native160", "standin", "lookup_curriculum_native160", "letter_acc_given_gold", "NOT_SUPPORTED", {"never_repeat": True}),
    ("gapa_R_fulldose", "standin", "full_dose_rehearsal", "retention_content_acc", "NOT_SUPPORTED", {"never_repeat": True}),
    ("choice_aux", "standin", "choice_aux", "letter_acc_given_gold", "NOT_SUPPORTED", {"never_repeat": True}),
]
N = [
    ("native_v31_token", "native", "plain_trace_ce", "token_acc", "INCONCLUSIVE", {"baseline": True, "value": 0.761, "chance": 0.0, "source": "run 353650053456587"}),
    ("native_v31_letter", "native", "plain_trace_ce", "letter_acc_given_gold", "INCONCLUSIVE", {"baseline": True, "value": 0.246, "chance": 0.25, "source": "run 353650053456587"}),
    ("native_v31_generated", "native", "plain_trace_ce", "generated_exact", "INCONCLUSIVE", {"baseline": True, "value": 0.0, "chance": 0.0, "source": "run 353650053456587"}),
    ("native_laneD", "native", "adaptive_weighting_overlay", "letter_acc_given_gold", "NOT_SUPPORTED",
     {"value": 0.2419, "chance": 0.25, "source": "run 554421616622376 independent terminal receipt (native matched 0.2419, step0 0.2298, parent unchanged)"}),
    ("native_campaign_v1", "native", "copy_derive_weight_plus_rehearsal", "derived_number_acc", "PENDING",
     {"source": "run 1078800397023371 (commit 987b9574)"}),
    ("native_campaign_v1_attempt1", "native", "copy_derive_weight_plus_rehearsal", "derived_number_acc", "FAILED_GATE",
     {"infrastructure": True, "note": "run 1078800397023371 ended INTERNAL_ERROR/FAILED with task_execution_ms 0 and provider_quota_denied true; the notebook never executed, no training, no measurement",
      "source": "run_status 2026-12-22"}),
]
CATALOG = {
    "copy_weight3": {"family": "token_weighting", "targets": ["copy_number_acc"], "est_cost_s": 14400, "part_of": "copy_derive_weight_plus_rehearsal"},
    "derive_weight3": {"family": "token_weighting", "targets": ["derived_number_acc"], "est_cost_s": 14400, "part_of": "copy_derive_weight_plus_rehearsal"},
    "copy_derive_weight_plus_rehearsal": {"family": "token_weighting", "targets": ["copy_number_acc", "derived_number_acc"], "est_cost_s": 16200},
    "true_rehearsal_R4": {"family": "rehearsal", "targets": ["retention_content_acc"], "est_cost_s": 14400, "part_of": "copy_derive_weight_plus_rehearsal"},
    "lookup_curriculum_long": {"family": "curriculum", "targets": ["letter_acc_given_gold"], "est_cost_s": 21600},
    "bank_inclusion": {"family": "bank_function", "targets": ["content_acc"], "est_cost_s": 7200},
    "scope_top2_vs_full": {"family": "plasticity_scope", "targets": ["derived_number_acc", "generated_exact"], "est_cost_s": 14400},
    "bank_ownership_modular": {"family": "modular_training", "targets": ["generated_exact", "retention_content_acc"], "est_cost_s": 21600},
    "verified_curriculum_generator": {"family": "curriculum", "targets": ["letter_acc_given_gold", "generated_exact"], "est_cost_s": 14400},
    "causal_task_family": {"family": "benchmark_breadth", "targets": ["generated_exact"], "est_cost_s": 10800},
    "native_lr_schedule": {"family": "optimization", "targets": ["token_acc", "derived_number_acc"], "est_cost_s": 10800},
}


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ledger.jsonl"
    path.write_text("")
    for rid, scope, mech, bn, verdict, extra in S + N:
        rec = {"id": rid, "scope": scope, "mechanism": mech, "bottleneck": bn, "verdict": verdict, "source": extra.pop("source", GAPB if scope == "standin" else "issue 19")}
        rec.update(extra)
        ledger.append(path, rec)
    (out / "catalog.json").write_text(json.dumps(CATALOG, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "research/ledger")
