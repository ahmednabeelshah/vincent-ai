"""One bounded VIF -> VRI -> Phase 3 cycle using real synthetic model updates.

Public fixture only. The final panel is minted after development; no fresh-panel
outcome returns to VRI. Private acceptance remains a separate verifier process.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import time

import torch
from vincent.factory import ArchitectureCompiler, CurriculumEngine, ProgressiveExpansionEngine, model_state_digest
from vincent.factory.contracts import assert_public_cpu_isolation, require, stable_digest
from vincent.factory.orchestrator import AsciiCodec
from vincent.factory.search import holm_bonferroni
from vincent.vri import IntegratedVRIPipeline, ResearchMemory, VRIBudget, VIFLaboratoryBridge
from vincent.vri.verification import check_numerical_stability
from .clustered_stats import paired_question_cluster_inference
from .contracts import ImmutableAcceptancePolicy
from .verification import SealedVerificationAuthority


class CompleteContextCodec(AsciiCodec):
    """Opt-in fail-closed context admission, without silently changing old scores."""

    def encode_task(self, task, *, max_seq_len=96, include_trace=False):
        prompt = [self.BOS_ID] + self.encode_text(task.prompt.rstrip() + " ")
        target = self.encode_text(
            f"{task.trace} | ANSWER: {task.answer}" if include_trace else str(task.answer)
        ) + [self.EOS_ID]
        require(len(prompt) <= max_seq_len - 16, "training prompt would be truncated")
        require(len(prompt) + len(target) <= max_seq_len, "target/EOS would be truncated")
        full, labels = super().encode_task(task, max_seq_len=max_seq_len, include_trace=include_trace)
        require(full == prompt + target and labels == [-100] * len(prompt) + target,
                "supervised token boundary mismatch")
        return full, labels

    def make_predict_fn(self, model, *, max_new_tokens=12):
        predict = super().make_predict_fn(model, max_new_tokens=max_new_tokens)
        def checked(prompt):
            length = 1 + len(self.encode_text(prompt.rstrip() + " "))
            require(length + max_new_tokens <= model.max_seq_len, "generation prompt would truncate")
            return predict(prompt)
        return checked


class _CapturingLab(VIFLaboratoryBridge):
    """Hold actual trained arms in memory, never synthesize fake result evidence."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orchestrator.codec = CompleteContextCodec()
        self.responses = []

    def execute_experiment(self, **kwargs):
        require(len(self.responses) < self.budget.max_candidates_per_cycle, "arm budget exceeded")
        require(kwargs["module"] is not None or kwargs["request"].arm_role == "conventional_control",
                "missing executable control/candidate")
        request = kwargs["request"]
        parent = kwargs["parent_model"]
        for task in list(kwargs["train_tasks"]) + list(kwargs["replay_tasks"]):
            self.orchestrator.codec.encode_task(task, max_seq_len=parent.max_seq_len,
                                               include_trace=request.training_config["include_trace"])
        kwargs["check_reproducibility"] = True
        result = super().execute_experiment(**kwargs)
        self.responses.append(result)
        return result


def _fresh(authority, prior, *, domains, retention_domains, seed):
    confirm = authority.mint_fresh_confirmation_panel(
        domains=domains, per_domain=8, base_seed=seed, independent_ood=True)
    retain = authority.create_retention_panel(domains=retention_domains, per_domain=8, seed=seed+99)
    for panel in (confirm, retain):
        ids = [t.semantic_id for t in panel.tasks]
        require(len(ids) == len(set(ids)), "duplicate question cluster")
        require(not set(ids).intersection(prior), "fresh panel contaminated by prior exposure")
        prior.update(ids)
    return confirm, retain


def run_three_phase_cycle(work_dir: Path, *, seed: int = 262703):
    """Execute one finite cycle, no deployment, no promotion, no private weights."""
    started = time.perf_counter()
    isolation = assert_public_cpu_isolation()
    require(torch.get_num_threads() <= 2, "CPU thread budget exceeded")
    torch.use_deterministic_algorithms(True)
    budget = VRIBudget(max_candidates_per_cycle=5, max_seeds_per_verification=2,
                       max_steps_per_candidate=4, max_training_tokens=200_000,
                       max_cycles_per_session=1, max_wall_seconds=180.0)
    require(5 * (2 * 4 + 2 * 2) * 12 * 256 <= budget.max_training_tokens,
            "worst-case processed-token admission failed")
    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    require(not (root / "cycle_receipt.json").exists(), "duplicate completed cycle")
    # A longer context is deliberate; prior 96-character trace results are not
    # repeated. This cycle uses direct answers only, not full trace supervision.
    compiler = ArchitectureCompiler()
    spec = replace(compiler.registry.get_template("vincent-factory-synthetic-tiny"),
                   name="three-phase-public-fixture", max_seq_len=256)
    original, _ = compiler.compile(spec, seed=seed)
    original_digest = model_state_digest(original)
    expansion = ProgressiveExpansionEngine(compiler=compiler)
    parent, _, exp = expansion.expand_model(
        original, expansion_kind="antithetic_residual",
        spec={"rank": 8, "name": "integrated_antithetic", "seed": seed})
    require(exp.max_abs_logit_diff == 0.0, "initial expansion changed logits")
    parent_digest = model_state_digest(parent)
    parent_ref = parent.extensions["integrated_antithetic"]
    reference_digest = stable_digest([model_state_digest(parent_ref.ref_down), model_state_digest(parent_ref.ref_up)])
    grad_check = parent_ref.verify_step0_and_gradients()
    parent_ref.zero_grad(set_to_none=True)
    require(grad_check["down_grad_nonzero"] and grad_check["up_grad_nonzero"] and grad_check["ref_frozen"],
            "phase1 gradient contract")
    require(model_state_digest(parent) == parent_digest, "phase1 probe mutated parent")
    curriculum = CurriculumEngine(master_seed=seed+1000)
    domains, retention_domains = ("trading", "causal"), ("arithmetic",)
    lab = _CapturingLab(budget=budget, curriculum=curriculum, compiler=compiler,
                        registry_path=root / "development_registry.json")
    development = lab.evaluator.create_sealed_panel("development", domains=domains,
        per_domain=4, complexities=(1,), seed=seed+2000, independent_ood=True)
    retention = lab.evaluator.create_sealed_panel("development_retention", domains=retention_domains,
        split="retention", per_domain=4, complexities=(1,), seed=seed+3000, include_ood=False)
    memory = ResearchMemory(storage_dir=root / "research_memory")
    pipeline = IntegratedVRIPipeline(budget=budget, bridge=lab, memory=memory, seed=seed)
    train_seeds = (seed+11, seed+29)
    development_receipt, _ = pipeline.run_15_step_cycle(
        parent_model=parent, domains=domains, retention_domains=retention_domains,
        heldout_panel=development, retention_panel=retention, cycle_index=1,
        operating_mode="autonomous", seeds=train_seeds, steps_per_arm=4,
        train_per_domain=12, include_unsafe_and_destabilized_tests=False)
    require(not development_receipt.registered_for_review, "development granted review")
    require(len(lab.responses) == 5, "incomplete four-control / candidate execution")
    expected_roles = {"conventional_control", "matched_control", "fixed_control", "random_control", "invented"}
    require({r.arm_role for r in lab.responses} == expected_roles, "missing or duplicate control")
    total_tokens = sum(r.tokens_processed for r in lab.responses)
    require(total_tokens <= budget.max_training_tokens, "aggregate training tokens exceeded")
    memory_before = memory.digest()
    arm_results = {}
    for response in lab.responses:
        require(not response.pre_rejection_reasons, f"invalid arm {response.arm_role}: {response.pre_rejection_reasons}")
        require(response.reproducibility_verified and response.contamination_free and
                response.parent_immutable_verified and response.function_preserved_at_step0,
                "incomplete arm integrity evidence")
        require(set(response.models_by_seed) == set(train_seeds) ==
                set(response.train_receipts_by_seed), "incomplete paired arms")
        for s, model in response.models_by_seed.items():
            rec = response.train_receipts_by_seed[s]
            require(rec.steps_completed == 4 and rec.tokens_processed > 0, "incomplete optimizer updates")
            require(model_state_digest(model) == rec.final_state_digest, "trained state binding mismatch")
            require(check_numerical_stability(model, rec)[0], "unstable model")
            ref = model.extensions["integrated_antithetic"]
            require(stable_digest([model_state_digest(ref.ref_down), model_state_digest(ref.ref_up)]) == reference_digest,
                    "frozen reference changed during training")
            require(not any(p.requires_grad for m in (ref.ref_down, ref.ref_up) for p in m.parameters()),
                    "frozen reference reactivated")
        arm_results[response.arm_role] = response
    # Private verifier is not invoked; this is an independent-in-time PUBLIC
    # screen only, using the actual models. It never feeds confirmation back.
    prior = set(curriculum.firewall._semantic_split)
    prior.update(curriculum.generate_counterfactual(t).semantic_id for t in development.tasks)
    prior.update(curriculum.generate_counterfactual(t).semantic_id for t in retention.tasks)
    authority = SealedVerificationAuthority(policy=ImmutableAcceptancePolicy(), curriculum=CurriculumEngine(master_seed=seed+4000))
    confirmation, final_retention = _fresh(authority, prior, domains=domains,
                                          retention_domains=retention_domains, seed=seed+5000)
    def evaluate(model, panel):
        return authority.evaluator.evaluate("fixture", lab.orchestrator.codec.make_predict_fn(model),
            panel, evaluate_counterfactuals=False, evaluate_robustness=False, evaluate_self_correction=False)
    baseline = evaluate(parent, confirmation)
    baseline_ret = evaluate(parent, final_retention)
    confirmations, retained, arm_receipts = {}, {}, {}
    for name, response in arm_results.items():
        reports = [evaluate(response.models_by_seed[s], confirmation) for s in train_seeds]
        retention_reports = [evaluate(response.models_by_seed[s], final_retention) for s in train_seeds]
        confirmations[name] = [r.per_item_correct for r in reports]
        retained[name] = [r.per_item_correct for r in retention_reports]
        arm_receipts[name] = {
            "invention_id": response.invention_id, "state_digests": [response.train_receipts_by_seed[s].final_state_digest for s in train_seeds],
            "tokens_by_seed": [response.train_receipts_by_seed[s].tokens_processed for s in train_seeds],
            "updates_by_seed": [response.train_receipts_by_seed[s].steps_completed for s in train_seeds],
            "accuracy": sum(sum(x) for x in confirmations[name])/(len(train_seeds)*len(confirmation.tasks)),
            "retention_accuracy": sum(sum(x) for x in retained[name])/(len(train_seeds)*len(final_retention.tasks)),
        }
    rows = confirmations["invented"]
    comparisons = {"parent": paired_question_cluster_inference([baseline.per_item_correct]*len(train_seeds), rows).to_dict()}
    for name in sorted(expected_roles-{"invented"}):
        comparisons[name] = paired_question_cluster_inference(confirmations[name], rows).to_dict()
    adjusted = holm_bonferroni([v["two_sided_signflip_p"] for v in comparisons.values()])
    for record, p in zip(comparisons.values(), adjusted):
        record["holm_p"] = p
    policy = authority.policy
    reasons = []
    for name, record in comparisons.items():
        floor = policy.min_gain_vs_untrained_baseline if name == "parent" else policy.min_excess_over_strong_control
        if record["mean_delta"] < floor or record["ci95_low"] <= 0 or record["holm_p"] > policy.max_holm_alpha:
            reasons.append("effect_or_uncertainty:" + name)
    if any(a and not b for row in retained["invented"] for a,b in zip(baseline_ret.per_item_correct,row)):
        reasons.append("retention_regression")
    if any(arm_receipts[name]["tokens_by_seed"] != arm_receipts["invented"]["tokens_by_seed"]
           for name in expected_roles-{"invented"}):
        reasons.append("unmatched_processed_tokens")
    require(model_state_digest(original) == original_digest and model_state_digest(parent) == parent_digest,
            "immutable parent changed")
    require(memory.digest() == memory_before, "confirmation leaked back to development")
    rollback = expansion.rollback_to_parent(original, exp)
    elapsed = time.perf_counter()-started
    require(elapsed <= budget.max_wall_seconds, "aggregate wall budget exceeded")
    result = {
        "schema": "vincent-three-phase-public-v1", "scope": "public_synthetic_only",
        "cycle_complete": True, "phase1": {"expansion": exp.to_dict(), "gradient_check": grad_check, "rollback": rollback,
            "reference_unchanged_all_arms": True},
        "phase2": {"cycle_id": development_receipt.cycle_id, "hypothesis": development_receipt.selected_hypothesis,
            "followup": development_receipt.subsequent_hypothesis, "arms": arm_receipts,
            "development_receipt_digest": stable_digest(development_receipt.to_dict()), "research_memory_digest": memory_before},
        "phase3": {"confirmation_digest": confirmation.sealed_digest, "retention_digest": final_retention.sealed_digest,
            "unique_questions": len(confirmation.tasks), "seeds": list(train_seeds),
            "comparisons": comparisons, "screen_reasons": reasons, "passed_exploratory_screen": not reasons,
            "policy_digest": policy.digest(), "scientific_admission": False,
            "requires_private_independent_acceptance": True, "feedback_to_development": False},
        "all_arms_trained": True, "training_tokens_including_prefix_replay": total_tokens,
        "elapsed_seconds": round(elapsed, 4), "isolation": {**isolation, "deterministic_algorithms": True},
        "parent_immutable_verified": True, "actual_617m_training": False, "auto_promoted": False,
        "external_llm_api_used": False, "indefinite_scheduling": False,
    }
    import json
    with (root / "cycle_receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(result, stream, sort_keys=True, allow_nan=False)
    return result
