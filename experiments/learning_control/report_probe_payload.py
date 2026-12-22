"""Synthetic payload of the learning control report probe notebook (no model, no data, sentinel numbers only). Probe 2: the v3.1 report shape with
the renamed keys (see report.py) plus name candidates.

The v3 native run lost its accuracy metrics inside the bounded run_status report. The probe emits (a) the exact v3.1 report shape with synthetic sentinel
values, produced by the real report.summarize, and (b) candidate shapes (names, depths, list lengths, value types) so that one short free CPU job shows
which of them survive the report. Everything here is synthetic: sentinel values carry no meaning."""
from typing import Dict

from vincent.learning_control import report as R


def _trace(seed: float) -> Dict:
    per = [1.0, 0.75, 0.0, 1.0, 0.25, 1.0, 0.0, 0.5]
    return {"response_ce": 1.1 + seed, "response_token_acc": 0.41 + seed / 10, "trace_exact": sum(per) / len(per) + seed / 100, "per_task_exact": per,
            "letter_acc_given_gold_trace": 0.37 + seed / 10, "letter_ce_given_gold_trace": 1.3 + seed, "examples": 32}


def _ret(seed: float) -> Dict:
    return {"response_ce": 4.2 + seed, "response_token_acc": 0.29 + seed / 10, "response_exact": 0.05 + seed / 100, "tasks": 100}


def synthetic_receipt() -> Dict:
    def arm(seed, lf, ll, med, tr):
        return {"final": {"trace": _trace(seed), "retention": _ret(seed)}, "loss_first": lf, "loss_last": ll, "step_seconds_median": med, "train_seconds": tr}
    return {"status": "COMPLETE", "step0": {"trace": _trace(0.0), "retention": _ret(0.0)},
            "arms": {"control": arm(0.011, 8.05, 1.08, 21.9, 3499.5), "choice_aux": arm(0.023, 8.85, 2.03, 21.2, 3450.3)}}


def build_payload() -> Dict:
    p: Dict = {"probe_version": 1, "actual_model": False, "optimizer_steps": 0, "remote_bytes_written": 0, "checkpoint_writes": 0,
               "promotion_allowed": False, "quality_claim_allowed": False}
    p.update(R.summarize(synthetic_receipt()))
    p["probe_names"] = {"response_token_acc": 0.1011, "token_acc": 0.1012, "accuracy": 0.1013, "acc": 0.1014, "trace_exact": 0.1015, "trace_exact_gain": 0.1016,
                        "token_acc_gain": 0.1017, "exact": 0.1018, "generated_exact": 0.1019, "answer_exact": 0.1021, "teacher_forced_accuracy": 0.1022,
                        "letter_acc_given_gold_trace": 0.1023, "response_exact": 0.1024, "hits": 7, "correct": 8, "mean_nll": 0.1025, "loss": 0.1026,
                        "forced_choice_mean": 0.1027, "response_ce_delta": 0.1028, "trace_token_acc": 0.1029}
    # names not yet proven to survive: learns the exact rule of the bounded report (probe 1 showed that names containing trace or token are dropped)
    p["probe_names2"] = {"reasoning_accuracy": 0.2011, "exact_generation": 0.2012, "letter_accuracy": 0.2013, "letter_acc": 0.2014, "retention_accuracy": 0.2015,
                         "tok_acc": 0.2016, "tokens": 0.2017, "trace": 0.2018, "traces": 0.2019, "exact_rate": 0.2021, "token_count": 0.2022,
                         "response_acc": 0.2023, "per_task_exact": 0.2024, "gain": 0.2025, "delta": 0.2026, "ce": 0.2027, "nll": 0.2028}
    d: Dict = {}
    cur = d
    for depth in range(1, 9):
        cur["v%d" % depth] = round(0.2 + depth / 1000, 4)
        cur["n"] = {}
        cur = cur["n"]
    p["probe_depth"] = d
    p["probe_lists"] = {"n1": [0.31], "n8": [round(0.3 + i / 1000, 4) for i in range(8)], "n33": [round(0.4 + i / 1000, 4) for i in range(33)],
                        "n64": [round(0.5 + i / 1000, 4) for i in range(64)]}
    p["probe_nested_legacy"] = {"result": {"arms": {"control": {"final": {"trace": _trace(0.5), "retention": _ret(0.5)}}}, "step0": {"trace": _trace(0.6), "retention": _ret(0.6)}}}
    p["probe_types"] = {"int": 7, "float": 0.123456789012345, "negative": -1.25, "zero_float": 0.0, "zero_int": 0, "tiny": 1e-09, "big": 1234567890123,
                        "true": True, "false": False, "string": "text"}
    p["probe_strings_list"] = ["a", "b"]
    p["probe_dict_list"] = [{"x": 0.7}, {"x": 0.8}]
    return p
