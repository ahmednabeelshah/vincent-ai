"""Evidence comparison for Vincent V11 learning methods and release review."""

from math import isfinite
import re

METHODS = ("sft", "sequence_transfer", "logit_distillation", "rlvr", "verified_self_training")


def review_learning_methods(study):
    """Select a method for further review from matched, sealed real-model results.

    The caller must explicitly pin a reviewed study. This function does no
    training, mutates no pointers and grants no provider or promotion authority.
    """
    if study["schema"] != "vincent-v11-matched-learning-study-v1":
        raise ValueError("Unknown learning study schema")
    if study["scope"] != "real-model":
        return {"preferred_method": "sft", "candidate_review_eligible": False,
                "reason": "Real-model matched evidence required"}
    for key in ("parent_sha256", "tokenizer_sha256", "corpus_sha256", "heldout_sha256", "protocol_sha256"):
        if not re.fullmatch("[0-9a-f]{64}", study[key]):
            raise ValueError(f"Invalid study identity: {key}")
    seeds = study["seeds"]
    if len(seeds) < 5 or len(set(seeds)) != len(seeds) or any(type(seed) is not int for seed in seeds):
        raise ValueError("Expected at least five shared unique seeds")
    if type(study["panel_size"]) is not int or study["panel_size"] < study["prespecified_minimum_panel_size"]:
        raise ValueError("Insufficient independent evaluation coverage")
    if not (study["prespecified_minimum_panel_size"] > 0 and study["controls_matched"] is True
            and study["contamination_clean"] is True and study["isolated_evaluation"] is True
            and study["independent_review"] is True):
        return {"preferred_method": "sft", "candidate_review_eligible": False,
                "reason": "Study design or provenance gate incomplete"}

    arms = study["arms"]
    if "sft" not in arms or any(method not in METHODS for method in arms):
        raise ValueError("Study requires a supervised control and recognized learning methods")
    minimum = study["prespecified_minimum_effect"]
    if not isfinite(minimum) or not 0 < minimum <= 1:
        raise ValueError("Invalid pre-registered effect")
    winners = {}
    for method, arm in arms.items():
        reference = "parent" if method == "sft" else "sft"
        if arm["reference"] != reference:
            raise ValueError("Invalid learning method reference")
        gain, lower = arm["accuracy_gain"], arm["paired_adjusted_95_lower"]
        if not (isfinite(gain) and isfinite(lower) and -1 <= lower <= gain <= 1):
            raise ValueError("Invalid paired accuracy evidence")
        passed = (gain >= minimum and lower > 0 and arm["retention_passed"] is True
                  and arm["resource_budget_passed"] is True)
        if method in ("sequence_transfer", "logit_distillation"):
            passed &= arm.get("teacher_rights_verified") is True
        if method == "logit_distillation":
            passed &= (arm.get("beats_shuffled_teacher") is True and arm.get("tokenizer_alignment_passed") is True)
        if method in ("rlvr", "verified_self_training"):
            passed &= arm.get("verifier_independence_passed") is True
        if passed:
            winners[method] = lower

    alternatives = sorted((method for method in winners if method != "sft"), key=lambda m: (-winners[m], m))
    chosen = alternatives[0] if alternatives else "sft"
    return {"preferred_method": chosen, "candidate_review_eligible": chosen in winners,
            "excluded_methods": sorted(set(arms) - winners.keys()),
            "reason": "Matched capability and retention review", "promotion_allowed": False}
