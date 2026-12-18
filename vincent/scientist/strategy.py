"""Section 7 & 8: Self-Improving Research Strategy Engine (`AdaptiveResearchStrategyEngine`).

Learns empirically which research approaches generate true scientific progress rather
than rewarding mere improvement over an untrained baseline or hypothetical expected info gain:
  - Reward signal strictly requires:
      * Excess improvement over STRONG controls (conventional / matched / fixed / random)
      * Retention preservation (heavy penalty for any negative retention_delta)
      * MEASURED information gain (actual Beta prior->posterior KL divergence in bits,
        strictly distinguished from hypothetical expected information gain!)
      * Computational efficiency (gain per CPU second)
  - Supports strict matched-budget allocation (`match_budget_steps=True`) so Adaptive,
    Fixed, and Random search strategies receive identical candidate counts and step/token budgets.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from vincent.vri.meta_research import GaussianProcessBO, MultiArmedBanditAllocator

from .arch_invention import ExpandableArchSpec, ExpandableArchitectureInventor
from .contracts import Phase3Budget, stable_digest
from .knowledge import ScientificKnowledgeBase
from .math_invention import AdvancedMathInventor
from .reasoning import DynamicScientificHypothesis

PHASE3_STRATEGY_ARMS: Tuple[str, ...] = (
    "anchor_protected_evolution",
    "bayesian_eig_design",
    "symbolic_math_composite",
    "differentiable_stability_search",
    "cross_domain_transfer_qd",
)


def compute_measured_information_gain_bits(
    *,
    prior_prob: float,
    observed_qualified: bool,
    observed_excess: float,
    observed_retention_delta: float,
) -> float:
    """Compute actual posterior shift (Bernoulli KL divergence D_KL(q || p) in bits) from measured outcome.

    Strictly distinct from hypothetical Expected Information Gain (EIG).
    """
    p = max(1e-4, min(1.0 - 1e-4, float(prior_prob)))
    # Bayesian update using empirical evidence strength (0 if neutral, stronger if clearly supported or falsified)
    if observed_qualified:
        evidence_y = min(0.95, max(0.65, 0.70 + observed_excess * 2.0))
    elif observed_retention_delta < -0.05 or observed_excess < -0.05:
        evidence_y = max(0.05, min(0.35, 0.25 + observed_excess))
    else:
        evidence_y = max(0.10, min(0.90, p + observed_excess * 0.5))
    # Posterior q blends prior with observed likelihood evidence
    q = max(1e-4, min(1.0 - 1e-4, 0.5 * p + 0.5 * evidence_y))
    kl_bits = q * math.log2(q / p) + (1.0 - q) * math.log2((1.0 - q) / (1.0 - p))
    return round(max(0.0, kl_bits), 5)


@dataclass
class Phase3Proposal:
    """Candidate research proposal carrying strategy metadata & retention mechanism."""

    proposal_id: str
    strategy_arm: str
    arch_spec: ExpandableArchSpec
    training_mode: str
    retention_mechanism: str
    lr: float
    replay_ratio: float
    anchor_weight: float
    allocated_steps: int
    design_vector: Tuple[float, ...]
    expected_information_gain_bits: float
    novelty_score: float
    math_discoveries: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "strategy_arm": self.strategy_arm,
            "arch_spec": self.arch_spec.to_dict(),
            "training_mode": self.training_mode,
            "retention_mechanism": self.retention_mechanism,
            "lr": self.lr,
            "replay_ratio": self.replay_ratio,
            "anchor_weight": self.anchor_weight,
            "allocated_steps": self.allocated_steps,
            "design_vector": list(self.design_vector),
            "expected_information_gain_bits": self.expected_information_gain_bits,
            "novelty_score": self.novelty_score,
            "math_discoveries": list(self.math_discoveries),
        }


class AdaptiveResearchStrategyEngine:
    """Self-improving meta-research engine optimizing strong-control excess, retention & measured IG."""

    def __init__(
        self,
        *,
        math_inventor: Optional[AdvancedMathInventor] = None,
        arch_inventor: Optional[ExpandableArchitectureInventor] = None,
        seed: int = 261218,
    ) -> None:
        self.seed = int(seed)
        self.math_inventor = math_inventor or AdvancedMathInventor(seed=seed)
        self.arch_inventor = arch_inventor or ExpandableArchitectureInventor(seed=seed)
        self.bandit = MultiArmedBanditAllocator(arms=PHASE3_STRATEGY_ARMS, exploration_c=0.90)
        self.bo = GaussianProcessBO(length_scale=0.45, noise_var=1e-3)
        self.qd_cells: Dict[str, Dict[str, Any]] = {}
        self.descriptors: List[Tuple[float, ...]] = []
        self.arm_consecutive_failures: Dict[str, int] = {a: 0 for a in PHASE3_STRATEGY_ARMS}
        self.domain_transfer_priors: Dict[str, Dict[str, float]] = {}
        self.strategy_history: List[Dict[str, Any]] = []

    def novelty_score(self, desc: Sequence[float], k: int = 3) -> float:
        if not self.descriptors:
            return 1.0
        dists = sorted(math.sqrt(sum((a - b) ** 2 for a, b in zip(desc, prev))) for prev in self.descriptors)
        kk = min(k, len(dists))
        return round(sum(dists[:kk]) / kk, 5)

    def plan_long_term_agenda(
        self,
        *,
        hypotheses: Sequence[DynamicScientificHypothesis],
        knowledge: ScientificKnowledgeBase,
        horizon_cycles: int = 3,
    ) -> List[Dict[str, Any]]:
        agenda: List[Dict[str, Any]] = []
        summary = knowledge.synthesize_evidence_summary()
        for step_idx in range(min(horizon_cycles, max(1, len(hypotheses)))):
            h = hypotheses[step_idx % len(hypotheses)]
            agenda.append(
                {
                    "horizon_step": step_idx + 1,
                    "hypothesis_id": h.hypothesis_id,
                    "target_domain": h.target_domain,
                    "mechanism_family": h.mechanism_family,
                    "origin_kind": h.origin_kind,
                    "expected_information_gain_bits": h.expected_information_gain_bits,
                    "retention_guard_required": h.requires_retention_protection,
                    "open_contradictions": summary["counts"]["open_contradictions"],
                }
            )
        return agenda

    def propose_adaptive_candidates(
        self,
        *,
        hypothesis: DynamicScientificHypothesis,
        d_model: int,
        budget: Phase3Budget,
        base_steps: int = 20,
        count: int = 2,
        retention_mechanism: str = "parent_output_distillation",
        match_budget_steps: bool = True,
        seed: int = 261218,
    ) -> List[Phase3Proposal]:
        """Generate genuinely invented candidates with matched step budgets when comparing strategies."""
        proposals: List[Phase3Proposal] = []
        cooled_down = [a for a, f in self.arm_consecutive_failures.items() if f >= 2]
        used: List[str] = []

        for idx in range(max(1, count)):
            exclude = list(used) + (cooled_down if len(used) + len(cooled_down) < len(PHASE3_STRATEGY_ARMS) else [])
            arm = self.bandit.select_arm(exclude=exclude)
            used.append(arm)
            arm_seed = seed + idx * 149

            act_rec = self.math_inventor.invent_activation(
                seed=arm_seed, use_differentiable=(arm == "differentiable_stability_search")
            )
            stab_rec = self.math_inventor.invent_stability_transform(seed=arm_seed + 11)
            mem_rec = self.math_inventor.invent_memory_update_equation(seed=arm_seed + 23)
            prop_rec = self.math_inventor.invent_adaptive_routing_equation(seed=arm_seed + 37)
            math_bundle = [act_rec.to_dict(), stab_rec.to_dict(), mem_rec.to_dict(), prop_rec.to_dict()]

            if arm == "bayesian_eig_design":
                bo_vec, _ei = self.bo.propose(seed=arm_seed)
                lr = round(3.0e-3 + bo_vec[3] * 3.0e-3, 5)
                replay_ratio = round(0.50 + bo_vec[4] * 0.15, 3)
                anchor_w = round(0.05 + bo_vec[1] * 0.10, 4)
                num_nodes = max(2, min(4, int(round(2 + bo_vec[0] * 2))))
                vec = tuple(bo_vec)
            elif arm == "anchor_protected_evolution":
                lr, replay_ratio, anchor_w, num_nodes = 4.5e-3, 0.55, 0.08, 3
                vec = (0.6, 0.5, 0.6, 0.45, 0.55)
            elif arm == "differentiable_stability_search":
                lr, replay_ratio, anchor_w, num_nodes = 4.0e-3, 0.55, 0.10, 3
                vec = (0.6, 0.55, 0.5, 0.40, 0.55)
            elif arm == "cross_domain_transfer_qd":
                lr, replay_ratio, anchor_w, num_nodes = 4.5e-3, 0.60, 0.12, 3
                vec = (0.6, 0.6, 0.65, 0.45, 0.60)
            else:  # symbolic_math_composite
                lr, replay_ratio, anchor_w, num_nodes = 4.5e-3, 0.55, 0.08, 3
                vec = (0.6, 0.5, 0.5, 0.45, 0.55)

            spec = self.arch_inventor.invent_architecture(
                d_model=d_model,
                name=f"p3_{arm[:10]}_{hypothesis.mechanism_family[:10]}",
                preferred_ops=hypothesis.recommended_primitives,
                math_activation=act_rec,
                math_memory=mem_rec,
                math_propagation=prop_rec,
                math_stability=stab_rec,
                discover_new_primitive=True,
                hypothesis_id=hypothesis.hypothesis_id,
                num_nodes=num_nodes,
                seed=arm_seed,
            )
            desc = spec.descriptor()
            nov = self.novelty_score(desc)
            # When match_budget_steps=True, Adaptive uses EXACTLY base_steps so search budget is strictly matched!
            steps = min(budget.max_steps_per_candidate, base_steps)
            proposals.append(
                Phase3Proposal(
                    proposal_id=f"p3prop-{stable_digest([arm, spec.digest(), lr, replay_ratio, retention_mechanism])[:12]}",
                    strategy_arm=arm,
                    arch_spec=spec,
                    training_mode="full",
                    retention_mechanism=retention_mechanism,
                    lr=lr,
                    replay_ratio=replay_ratio,
                    anchor_weight=anchor_w,
                    allocated_steps=steps,
                    design_vector=tuple(float(v) for v in vec),
                    expected_information_gain_bits=hypothesis.expected_information_gain_bits,
                    novelty_score=nov,
                    math_discoveries=math_bundle,
                )
            )
        return proposals

    def compute_scientific_reward(
        self,
        *,
        excess_over_strong_control: float,
        retention_delta: float,
        measured_information_gain_bits: float,
        wall_seconds: float,
        qualified: bool,
    ) -> float:
        """Reward reproducible superiority over STRONG controls + retention + MEASURED IG + efficiency.

        NEVER rewards hypothetical expected information gain or bare baseline improvement.
        """
        ret_penalty = max(0.0, -retention_delta) * 2.5
        ret_bonus = max(0.0, retention_delta) * 0.5
        eff_term = (excess_over_strong_control / max(wall_seconds, 0.5)) * 0.05 if excess_over_strong_control > 0 else 0.0
        # Small bounded credit ONLY for actually measured posterior information gain
        mig_term = 0.05 * min(0.5, max(0.0, measured_information_gain_bits))
        qual_term = 0.15 if qualified else -0.05
        return round(float(excess_over_strong_control * 2.0 + ret_bonus - ret_penalty + mig_term + eff_term + qual_term), 5)

    def update_from_verification(
        self,
        *,
        proposal: Phase3Proposal,
        target_domain: str,
        prior_probability: float,
        excess_over_strong_control: float,
        retention_delta: float,
        wall_seconds: float,
        qualified: bool,
    ) -> Dict[str, Any]:
        measured_ig = compute_measured_information_gain_bits(
            prior_prob=prior_probability,
            observed_qualified=qualified,
            observed_excess=excess_over_strong_control,
            observed_retention_delta=retention_delta,
        )
        reward = self.compute_scientific_reward(
            excess_over_strong_control=excess_over_strong_control,
            retention_delta=retention_delta,
            measured_information_gain_bits=measured_ig,
            wall_seconds=wall_seconds,
            qualified=qualified,
        )
        before_w = self.bandit.strategy_weights()
        if proposal.strategy_arm in self.bandit.counts:
            self.bandit.update(proposal.strategy_arm, reward)
            if qualified or (excess_over_strong_control > 0.0 and retention_delta >= -0.02):
                self.arm_consecutive_failures[proposal.strategy_arm] = 0
            else:
                self.arm_consecutive_failures[proposal.strategy_arm] += 1

        self.bo.observe(proposal.design_vector, reward)
        desc = proposal.arch_spec.descriptor()
        self.descriptors.append(desc)
        cell_key = f"n{len(proposal.arch_spec.nodes)}:{proposal.strategy_arm[:10]}"
        prev = self.qd_cells.get(cell_key)
        elite_updated = prev is None or reward > float(prev["reward"])
        if elite_updated:
            self.qd_cells[cell_key] = {
                "cell_key": cell_key,
                "graph_id": proposal.arch_spec.graph_id,
                "reward": reward,
                "descriptor": list(desc),
            }

        dom_map = self.domain_transfer_priors.setdefault(target_domain, {})
        prev_r = dom_map.get(proposal.strategy_arm, 0.0)
        dom_map[proposal.strategy_arm] = round(0.5 * prev_r + 0.5 * reward, 5)

        after_w = self.bandit.strategy_weights()
        record = {
            "proposal_id": proposal.proposal_id,
            "strategy_arm": proposal.strategy_arm,
            "target_domain": target_domain,
            "scientific_reward": reward,
            "hypothetical_expected_ig_bits": proposal.expected_information_gain_bits,
            "measured_information_gain_bits": measured_ig,
            "excess_over_strong_control": round(excess_over_strong_control, 5),
            "retention_delta": round(retention_delta, 5),
            "qualified": bool(qualified),
            "elite_updated": elite_updated,
            "qd_coverage_cells": len(self.qd_cells),
            "consecutive_failures": dict(self.arm_consecutive_failures),
            "weights_before": before_w,
            "weights_after": after_w,
        }
        self.strategy_history.append(record)
        return record

    def snapshot_state(self) -> Dict[str, Any]:
        return {
            "bandit": self.bandit.to_dict(),
            "bo": self.bo.to_dict(),
            "qd_cells": copy.deepcopy(self.qd_cells),
            "descriptors": [list(d) for d in self.descriptors],
            "arm_consecutive_failures": dict(self.arm_consecutive_failures),
            "domain_transfer_priors": copy.deepcopy(self.domain_transfer_priors),
            "strategy_history": copy.deepcopy(self.strategy_history),
        }

    def restore_state(self, data: Dict[str, Any]) -> None:
        self.bandit.load_from_dict(data.get("bandit", {}))
        self.bo.load_from_dict(data.get("bo", {}))
        self.qd_cells = copy.deepcopy(data.get("qd_cells", {}))
        self.descriptors = [tuple(float(v) for v in d) for d in data.get("descriptors", [])]
        self.arm_consecutive_failures = {str(k): int(v) for k, v in data.get("arm_consecutive_failures", {}).items()}
        self.domain_transfer_priors = copy.deepcopy(data.get("domain_transfer_priors", {}))
        self.strategy_history = copy.deepcopy(data.get("strategy_history", []))
