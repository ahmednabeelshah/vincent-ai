"""F. Meta-Research Intelligence for Vincent Research Intelligence (VRI).

Learns empirically which research strategies are productive from accumulated
experimental outcomes and compares against matched fixed-search and random-search controls:
  - Adaptive hypothesis prioritization (value of information + uncertainty)
  - Multi-armed bandit allocation (UCB1 + posterior empirical reward)
  - Bayesian optimization (NumPy RBF Gaussian Process + Expected Improvement)
  - Evolutionary search
  - Novelty search (k-nearest-neighbor behavioral descriptor distance)
  - Quality-diversity optimization (2D MAP-Elites archive)
  - Automatic research-strategy weight adjustment from experiment evidence
  - Matched `FixedSearchControl` and `RandomSearchControl` baselines
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass, field
import math
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .arch_invention import ARCH_PRIMITIVE_OPS, ArchGraphSpec, ArchitectureInventionEngine
from .contracts import ScientificHypothesis, require, stable_digest
from .math_discovery import MathDiscoveryEngine

STRATEGY_ARMS: Tuple[str, ...] = (
    "symbolic_math_guided",
    "evolutionary_graph",
    "bayesian_surrogate",
    "novelty_qd_archive",
    "differentiable_search",
)


class MultiArmedBanditAllocator:
    """UCB1 + empirical posterior bandit over research strategy arms."""

    def __init__(self, arms: Sequence[str] = STRATEGY_ARMS, exploration_c: float = 0.85) -> None:
        self.arms: Tuple[str, ...] = tuple(arms)
        self.exploration_c = float(exploration_c)
        self.counts: Dict[str, int] = {a: 0 for a in self.arms}
        self.reward_sums: Dict[str, float] = {a: 0.0 for a in self.arms}
        self.reward_sq_sums: Dict[str, float] = {a: 0.0 for a in self.arms}

    def total_pulls(self) -> int:
        return sum(self.counts.values())

    def ucb_scores(self) -> Dict[str, float]:
        total = max(1, self.total_pulls())
        scores: Dict[str, float] = {}
        for arm in self.arms:
            n = self.counts[arm]
            if n == 0:
                scores[arm] = 1.5  # optimistic exploration bonus for untried arms
            else:
                mean = self.reward_sums[arm] / n
                bonus = self.exploration_c * math.sqrt(math.log(total + 1.0) / n)
                scores[arm] = round(mean + bonus, 5)
        return scores

    def strategy_weights(self) -> Dict[str, float]:
        """Softmax allocation probabilities reflecting current empirical evidence."""
        scores = self.ucb_scores()
        max_s = max(scores.values()) if scores else 0.0
        exps = {a: math.exp(min(10.0, (s - max_s) * 2.5)) for a, s in scores.items()}
        z = sum(exps.values()) or 1.0
        return {a: round(v / z, 5) for a, v in exps.items()}

    def select_arm(self, exclude: Sequence[str] = ()) -> str:
        scores = self.ucb_scores()
        candidates = [a for a in self.arms if a not in set(exclude)]
        if not candidates:
            candidates = list(self.arms)
        return max(candidates, key=lambda a: (scores[a], a))

    def update(self, arm: str, reward: float) -> None:
        if arm not in self.counts:
            return
        r = float(max(-1.0, min(2.0, reward)))
        self.counts[arm] += 1
        self.reward_sums[arm] += r
        self.reward_sq_sums[arm] += r * r

    def to_dict(self) -> Dict[str, Any]:
        return {
            "arms": list(self.arms),
            "exploration_c": self.exploration_c,
            "counts": dict(self.counts),
            "reward_sums": {k: round(v, 6) for k, v in self.reward_sums.items()},
            "reward_sq_sums": {k: round(v, 6) for k, v in self.reward_sq_sums.items()},
            "weights": self.strategy_weights(),
        }

    def load_from_dict(self, data: Dict[str, Any]) -> None:
        self.counts = {str(k): int(v) for k, v in data.get("counts", self.counts).items()}
        self.reward_sums = {str(k): float(v) for k, v in data.get("reward_sums", self.reward_sums).items()}
        self.reward_sq_sums = {str(k): float(v) for k, v in data.get("reward_sq_sums", self.reward_sq_sums).items()}


class GaussianProcessBO:
    """Lightweight CPU-only RBF Gaussian Process + Expected Improvement optimizer.

    Operates over normalized 5D design vectors:
      [num_nodes_norm, width_ratio, skip_density, lr_norm, replay_ratio]
    """

    def __init__(self, length_scale: float = 0.45, noise_var: float = 1e-3) -> None:
        self.length_scale = float(length_scale)
        self.noise_var = float(noise_var)
        self.X: List[List[float]] = []
        self.y: List[float] = []

    def observe(self, vec: Sequence[float], reward: float) -> None:
        self.X.append([float(v) for v in vec])
        self.y.append(float(reward))

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        sq_dists = np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=-1)
        return np.exp(-0.5 * sq_dists / (self.length_scale ** 2))

    def predict(self, candidates: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if len(self.X) == 0:
            n = candidates.shape[0]
            return np.zeros(n, dtype=np.float64), np.ones(n, dtype=np.float64)
        X_arr = np.asarray(self.X, dtype=np.float64)
        y_arr = np.asarray(self.y, dtype=np.float64)
        K = self._kernel(X_arr, X_arr) + self.noise_var * np.eye(len(self.X))
        K_s = self._kernel(X_arr, candidates)
        K_ss = np.ones(candidates.shape[0], dtype=np.float64)
        alpha = np.linalg.solve(K, y_arr)
        mu = K_s.T @ alpha
        v = np.linalg.solve(K, K_s)
        var = np.maximum(1e-6, K_ss - np.sum(K_s * v, axis=0))
        return mu, np.sqrt(var)

    @staticmethod
    def _normal_pdf(z: float) -> float:
        return math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)

    @staticmethod
    def _normal_cdf(z: float) -> float:
        return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))

    def propose(self, *, seed: int = 261218, n_pool: int = 48) -> Tuple[List[float], float]:
        rng = np.random.default_rng(seed)
        pool = rng.uniform(0.0, 1.0, size=(n_pool, 5))
        mu, sigma = self.predict(pool)
        best_y = max(self.y) if self.y else 0.0
        best_idx = 0
        best_ei = -1.0
        for i in range(n_pool):
            s = float(sigma[i])
            if s < 1e-6:
                ei = 0.0
            else:
                imp = float(mu[i]) - best_y - 0.01
                z = imp / s
                ei = imp * self._normal_cdf(z) + s * self._normal_pdf(z)
            if ei > best_ei:
                best_ei = ei
                best_idx = i
        return [round(float(v), 4) for v in pool[best_idx]], round(float(best_ei), 5)

    def to_dict(self) -> Dict[str, Any]:
        return {"X": copy.deepcopy(self.X), "y": list(self.y), "length_scale": self.length_scale}

    def load_from_dict(self, data: Dict[str, Any]) -> None:
        self.X = [list(map(float, row)) for row in data.get("X", [])]
        self.y = [float(v) for v in data.get("y", [])]


class MAPElitesArchive:
    """2D Quality-Diversity archive + kNN novelty tracker over invented architectures."""

    def __init__(self) -> None:
        self.cells: Dict[str, Dict[str, Any]] = {}
        self.descriptors: List[Tuple[float, ...]] = []

    @staticmethod
    def cell_key(spec: ArchGraphSpec) -> str:
        complexity_bin = min(4, len(spec.nodes))
        ops = {n.op for n in spec.nodes}
        if "gated_recurrence" in ops or "content_slot_memory" in ops:
            fam_bin = "memory"
        elif "causal_salience_attn" in ops or "routed_dual_expert" in ops:
            fam_bin = "routing_attn"
        elif "adaptive_ponder_cell" in ops:
            fam_bin = "adaptive_depth"
        else:
            fam_bin = "symbolic_mlp"
        return f"c{complexity_bin}:{fam_bin}"

    def novelty_score(self, descriptor: Sequence[float], k: int = 3) -> float:
        if not self.descriptors:
            return 1.0
        dists = sorted(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(descriptor, prev)))
            for prev in self.descriptors
        )
        kk = min(k, len(dists))
        return round(sum(dists[:kk]) / kk, 5)

    def add(self, spec: ArchGraphSpec, quality: float) -> bool:
        desc = spec.structural_descriptor()
        self.descriptors.append(desc)
        key = self.cell_key(spec)
        existing = self.cells.get(key)
        if existing is None or quality > float(existing["quality"]):
            self.cells[key] = {
                "cell_key": key,
                "graph_id": spec.graph_id,
                "quality": round(float(quality), 5),
                "spec": spec.to_dict(),
                "descriptor": list(desc),
            }
            return True
        return False

    def elites(self) -> List[ArchGraphSpec]:
        return [ArchGraphSpec.from_dict(v["spec"]) for v in self.cells.values()]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "cells": copy.deepcopy(self.cells),
            "descriptors": [list(d) for d in self.descriptors],
            "coverage_cells": len(self.cells),
        }

    def load_from_dict(self, data: Dict[str, Any]) -> None:
        self.cells = copy.deepcopy(data.get("cells", {}))
        self.descriptors = [tuple(float(x) for x in d) for d in data.get("descriptors", [])]


@dataclass
class ResearchProposal:
    """Proposed invented architecture + hyperparameters + strategy metadata."""

    proposal_id: str
    strategy_arm: str
    graph_spec: ArchGraphSpec
    lr: float
    replay_ratio: float
    design_vector: Tuple[float, ...]
    novelty_score: float
    expected_improvement: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "strategy_arm": self.strategy_arm,
            "graph_spec": self.graph_spec.to_dict(),
            "lr": self.lr,
            "replay_ratio": self.replay_ratio,
            "design_vector": list(self.design_vector),
            "novelty_score": self.novelty_score,
            "expected_improvement": self.expected_improvement,
        }


class FixedSearchControl:
    """Non-adaptive deterministic baseline control (fixed architecture template & fixed hyperparams)."""

    def propose(self, *, d_model: int, seed: int = 261218) -> ResearchProposal:
        from .arch_invention import ArchNodeSpec

        nodes = (
            ArchNodeSpec(node_id="n0", op="rms_norm", width=max(12, d_model // 2), inputs=("INPUT",)),
            ArchNodeSpec(node_id="n1", op="linear_bottleneck", width=max(12, d_model // 2), inputs=("n0",)),
        )
        draft = ArchGraphSpec(graph_id="draft", name="fixed_search_control", d_model=d_model, nodes=nodes, output_node="n1")
        spec = ArchGraphSpec(
            graph_id=f"fixed-{draft.digest()[:12]}",
            name="fixed_search_control",
            d_model=d_model,
            nodes=nodes,
            output_node="n1",
        )
        return ResearchProposal(
            proposal_id=f"prop-fixed-{spec.digest()[:10]}",
            strategy_arm="fixed_search_control",
            graph_spec=spec,
            lr=4e-3,
            replay_ratio=0.40,
            design_vector=(0.25, 0.5, 0.0, 0.4, 0.4),
            novelty_score=0.0,
        )


class RandomSearchControl:
    """Uniform random non-adaptive architecture & hyperparameter search control."""

    def __init__(self, arch_engine: Optional[ArchitectureInventionEngine] = None) -> None:
        self.arch_engine = arch_engine or ArchitectureInventionEngine()

    def propose(self, *, d_model: int, seed: int = 261218) -> ResearchProposal:
        rng = random.Random(seed + 919)
        num_nodes = rng.choice([2, 3, 4])
        spec = self.arch_engine.sample_random_graph(
            d_model=d_model,
            name="random_search_control",
            num_nodes=num_nodes,
            preferred_ops=None,
            seed=seed + 919,
        )
        lr = round(rng.uniform(2e-3, 8e-3), 5)
        rep = round(rng.uniform(0.25, 0.55), 3)
        return ResearchProposal(
            proposal_id=f"prop-rand-{spec.digest()[:10]}",
            strategy_arm="random_search_control",
            graph_spec=spec,
            lr=lr,
            replay_ratio=rep,
            design_vector=(num_nodes / 5.0, 0.5, 0.3, lr * 100.0, rep),
            novelty_score=0.5,
        )


class MetaResearchEngine:
    """Adaptive meta-research controller integrating Bandit, GP-BO, Evolution, Novelty & MAP-Elites."""

    def __init__(
        self,
        *,
        math_engine: Optional[MathDiscoveryEngine] = None,
        arch_engine: Optional[ArchitectureInventionEngine] = None,
        seed: int = 261218,
    ) -> None:
        self.seed = int(seed)
        self.math_engine = math_engine or MathDiscoveryEngine(seed=seed)
        self.arch_engine = arch_engine or ArchitectureInventionEngine(seed=seed)
        self.bandit = MultiArmedBanditAllocator()
        self.bo = GaussianProcessBO()
        self.qd_archive = MAPElitesArchive()
        self.fixed_control = FixedSearchControl()
        self.random_control = RandomSearchControl(self.arch_engine)
        self.update_history: List[Dict[str, Any]] = []

    def prioritize_hypotheses(self, hypotheses: Sequence[ScientificHypothesis]) -> List[ScientificHypothesis]:
        """Adaptive hypothesis prioritization combining weakness, uncertainty, and bandit weights."""
        weights = self.bandit.strategy_weights()
        avg_w = sum(weights.values()) / max(len(weights), 1)

        def _score(h: ScientificHypothesis) -> float:
            weakness_gap = max(0.05, 1.0 - h.weakness_value)
            return h.prior_confidence * weakness_gap + 0.45 * h.uncertainty_std + 0.10 * avg_w

        return sorted(hypotheses, key=_score, reverse=True)

    @staticmethod
    def _preferred_ops_for_hypothesis(h: ScientificHypothesis) -> Tuple[str, ...]:
        mapping: Dict[str, Tuple[str, ...]] = {
            "gated_recurrent_memory": ("gated_recurrence", "content_slot_memory", "discovered_propagation"),
            "symbolic_nonlinear_gating": ("discovered_activation", "discovered_propagation", "gated_recurrence"),
            "salience_routed_attention": ("causal_salience_attn", "routed_dual_expert", "discovered_activation"),
            "stability_aware_update_rule": ("rms_norm", "adaptive_ponder_cell", "discovered_propagation"),
        }
        return mapping.get(h.mechanism_family, ("gated_recurrence", "discovered_activation", "causal_salience_attn"))

    def generate_adaptive_proposals(
        self,
        *,
        hypothesis: ScientificHypothesis,
        d_model: int,
        count: int = 2,
        seed: int = 261218,
    ) -> List[ResearchProposal]:
        """Generate genuinely invented candidate proposals using the selected meta-research arms."""
        preferred_ops = self._preferred_ops_for_hypothesis(hypothesis)
        proposals: List[ResearchProposal] = []
        used_arms: List[str] = []

        for idx in range(max(1, count)):
            arm = self.bandit.select_arm(exclude=used_arms)
            used_arms.append(arm)
            arm_seed = seed + idx * 131

            if arm == "symbolic_math_guided":
                act = self.math_engine.synthesize_activation(seed=arm_seed, use_differentiable=False)
                mem = self.math_engine.synthesize_memory_rule(seed=arm_seed + 7)
                prop = self.math_engine.synthesize_propagation_rule(seed=arm_seed + 13)
                spec = self.arch_engine.sample_random_graph(
                    d_model=d_model,
                    name=f"vri_sym_{hypothesis.mechanism_family[:10]}",
                    num_nodes=3,
                    preferred_ops=("discovered_activation", "gated_recurrence", "discovered_propagation"),
                    math_activation=act,
                    math_memory_rule=mem,
                    math_propagation_rule=prop,
                    seed=arm_seed,
                )
                lr, rep, ei = 5e-3, 0.45, 0.0
                vec = (3 / 5.0, 0.5, 0.4, 0.5, rep)
            elif arm == "differentiable_search":
                act = self.math_engine.synthesize_activation(seed=arm_seed, use_differentiable=True)
                prop = self.math_engine.synthesize_propagation_rule(seed=arm_seed + 19)
                spec = self.arch_engine.sample_random_graph(
                    d_model=d_model,
                    name=f"vri_diff_{hypothesis.mechanism_family[:10]}",
                    num_nodes=3,
                    preferred_ops=("discovered_activation", "causal_salience_attn", "discovered_propagation"),
                    math_activation=act,
                    math_propagation_rule=prop,
                    seed=arm_seed + 3,
                )
                lr, rep, ei = 4.5e-3, 0.45, 0.0
                vec = (3 / 5.0, 0.55, 0.35, 0.45, rep)
            elif arm == "bayesian_surrogate":
                bo_vec, ei = self.bo.propose(seed=arm_seed)
                num_nodes = max(2, min(4, int(round(2 + bo_vec[0] * 2))))
                act = self.math_engine.synthesize_activation(seed=arm_seed + 5, use_differentiable=True)
                spec = self.arch_engine.sample_random_graph(
                    d_model=d_model,
                    name=f"vri_bo_{hypothesis.mechanism_family[:10]}",
                    num_nodes=num_nodes,
                    preferred_ops=preferred_ops,
                    math_activation=act,
                    seed=arm_seed + 5,
                )
                lr = round(2.5e-3 + bo_vec[3] * 4.5e-3, 5)
                rep = round(0.35 + bo_vec[4] * 0.25, 3)
                vec = tuple(bo_vec)
            elif arm == "novelty_qd_archive":
                elites = self.qd_archive.elites()
                if elites:
                    base = elites[arm_seed % len(elites)]
                    spec = self.arch_engine.mutate_graph(base, seed=arm_seed)
                else:
                    spec = self.arch_engine.sample_random_graph(
                        d_model=d_model,
                        name=f"vri_qd_{hypothesis.mechanism_family[:10]}",
                        num_nodes=3,
                        preferred_ops=preferred_ops,
                        seed=arm_seed + 11,
                    )
                lr, rep, ei = 5e-3, 0.45, 0.0
                vec = (len(spec.nodes) / 5.0, 0.5, 0.5, 0.5, rep)
            else:  # evolutionary_graph
                act = self.math_engine.synthesize_activation(seed=arm_seed + 23, use_differentiable=False)
                mem = self.math_engine.synthesize_memory_rule(seed=arm_seed + 29)
                evolved = self.arch_engine.evolve_architectures(
                    d_model=d_model,
                    preferred_ops=preferred_ops,
                    math_activation=act,
                    math_memory_rule=mem,
                    generations=3,
                    population_size=6,
                    seed=arm_seed,
                )
                spec = evolved[0]
                lr, rep, ei = 5e-3, 0.45, 0.0
                vec = (len(spec.nodes) / 5.0, 0.5, 0.4, 0.5, rep)

            nov = self.qd_archive.novelty_score(spec.structural_descriptor())
            proposals.append(
                ResearchProposal(
                    proposal_id=f"prop-{stable_digest([arm, spec.digest(), lr, rep])[:12]}",
                    strategy_arm=arm,
                    graph_spec=spec,
                    lr=lr,
                    replay_ratio=rep,
                    design_vector=tuple(float(x) for x in vec),
                    novelty_score=nov,
                    expected_improvement=ei,
                )
            )
        return proposals

    def update_from_outcome(
        self,
        *,
        proposal: ResearchProposal,
        accuracy_gain: float,
        retention_delta: float,
        qualified: bool,
    ) -> Dict[str, Any]:
        """Update bandit posteriors, GP surrogate, and MAP-Elites archive from experimental evidence."""
        # Penalize retention drops heavily so meta-research avoids forgetting-prone strategies
        penalty = max(0.0, -retention_delta) * 1.5
        reward = float(accuracy_gain - penalty + (0.10 if qualified else -0.05))
        before_weights = self.bandit.strategy_weights()

        if proposal.strategy_arm in self.bandit.counts:
            self.bandit.update(proposal.strategy_arm, reward)
        self.bo.observe(proposal.design_vector, reward)
        elite_updated = self.qd_archive.add(proposal.graph_spec, quality=reward) if retention_delta >= 0 and reward > 0 else False

        after_weights = self.bandit.strategy_weights()
        snapshot = {
            "proposal_id": proposal.proposal_id,
            "strategy_arm": proposal.strategy_arm,
            "reward": round(reward, 5),
            "qualified": bool(qualified),
            "elite_archive_updated": elite_updated,
            "qd_archive_cells": len(self.qd_archive.cells),
            "weights_before": before_weights,
            "weights_after": after_weights,
        }
        self.update_history.append(snapshot)
        return snapshot

    def snapshot_state(self) -> Dict[str, Any]:
        return {
            "bandit": self.bandit.to_dict(),
            "bo": self.bo.to_dict(),
            "qd_archive": self.qd_archive.to_dict(),
            "update_history": copy.deepcopy(self.update_history),
        }

    def restore_state(self, data: Dict[str, Any]) -> None:
        self.bandit.load_from_dict(data.get("bandit", {}))
        self.bo.load_from_dict(data.get("bo", {}))
        self.qd_archive.load_from_dict(data.get("qd_archive", {}))
        self.update_history = copy.deepcopy(data.get("update_history", []))
